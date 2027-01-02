"""Tests for the daily job on made-up data. No downloads."""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
import pytest

from solarcast import pipeline, storage
from solarcast.config import load_settings
from solarcast.ingest import _http, morning_run
from solarcast.ingest import open_meteo as om
from solarcast.models import lgbm, lstm

SETTINGS = load_settings()
NOW = pd.Timestamp("2024-06-20T07:40Z")  # the forecast is for 21 June


@pytest.fixture(autouse=True)
def fast_second_model(monkeypatch):
    """Replace the LSTM with 90% of LightGBM's forecast. test_lstm.py tests the real one."""
    monkeypatch.setattr(lstm, "train", lgbm.train)
    monkeypatch.setattr(lstm, "predict", lambda model, x: lgbm.predict(model, x) * 0.9)


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    """12 weeks of sunshine-shaped data; weather until 22 June, actuals until 19 June."""
    hours = pd.date_range("2024-04-01", "2024-06-22", freq="h", tz="UTC")
    sun = np.clip(np.sin((hours.hour + 0.5 - 4) / 15 * np.pi), 0, None)
    weather = pd.concat(
        [
            pd.DataFrame(
                {"location": loc.name, "hour_utc": hours}
                # Radiation is stamped one hour later than generation.
                | {var: np.roll(sun, 1) * 800 for var in om.HOURLY_VARIABLES}
            )
            for loc in SETTINGS.locations
        ]
    )
    power = pd.DataFrame({"hour_utc": hours, "solar_mw": sun * 500})
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")
    storage._write_table(con, "weather_da", weather)
    storage._write_table(con, "weather_morning", weather)
    storage._write_table(con, "actuals", power[power["hour_utc"] < "2024-06-20"])
    storage._write_table(con, "official_forecast", power)
    month = pd.to_datetime(["2024-04-01"], utc=True)
    storage._write_table(con, "capacity", pd.DataFrame({"month": month, "installed_mw": [1000.0]}))
    return con


# --- the forecast ------------------------------------------------------------


def test_forecast_covers_tomorrow_and_looks_like_the_sun(con):
    forecast = pipeline.make_forecast(con, NOW)
    assert list(forecast.index) == list(pd.date_range("2024-06-21", periods=24, freq="h", tz="UTC"))
    assert forecast["solarcast_mw"].idxmax().hour in (10, 11, 12)
    assert forecast["solarcast_mw"].max() == pytest.approx(500, rel=0.1)
    assert forecast["solarcast_mw"].iloc[[0, 1, 23]].tolist() == [0, 0, 0]  # night
    assert not forecast["late"].any()
    # The average is 5% too low here, so the level correction raises it.
    average = (forecast["lgbm_mw"] + forecast["lstm_mw"]) / 2
    assert average.max() < forecast["solarcast_mw"].max() < 510


def test_forecast_ignores_generation_of_the_day_it_is_made(con):
    before = pipeline.make_forecast(con, NOW)
    # A late run could already see part of 20 June. It must not use it.
    con.execute(
        "INSERT INTO actuals SELECT hour_utc, 9999 FROM official_forecast "
        "WHERE hour_utc >= '2024-06-20' AND hour_utc < '2024-06-20 18:00'"
    )
    after = pipeline.make_forecast(con, NOW + pd.Timedelta(hours=12))
    assert after["late"].all()
    assert after["solarcast_mw"].tolist() == before["solarcast_mw"].tolist()
    assert after["actuals_until"].tolist() == before["actuals_until"].tolist()


def test_missing_weather_stops_the_job(con):
    con.execute("UPDATE weather_da SET cloud_cover = NULL WHERE hour_utc = '2024-06-21 10:00'")
    with pytest.raises(SystemExit, match="2024-06-21"):
        pipeline.make_forecast(con, NOW)


def test_without_the_newest_weather_the_older_one_is_used(con, capsys):
    # Make the two forecasts different, so that it matters which one is used.
    con.execute("UPDATE weather_morning SET shortwave_radiation = shortwave_radiation * 2")
    both = pipeline.make_forecast(con, NOW)
    assert "WARNING" not in capsys.readouterr().out

    con.execute("DELETE FROM weather_morning WHERE hour_utc > '2024-06-21 05:00'")
    fallback = pipeline.make_forecast(con, NOW)
    assert "using the 48-hour weather alone" in capsys.readouterr().out
    assert fallback["solarcast_mw"].notna().all()
    assert fallback["solarcast_mw"].max() == pytest.approx(500, rel=0.1)

    # The values of the earlier morning runs don't matter then.
    con.execute("UPDATE weather_morning SET shortwave_radiation = 1, cloud_cover = 1")
    alone = pipeline.make_forecast(con, NOW)
    assert alone["solarcast_mw"].tolist() == fallback["solarcast_mw"].tolist()
    assert both["solarcast_mw"].tolist() != fallback["solarcast_mw"].tolist()


def test_days_of_missing_generation_give_a_warning_and_hardly_change_the_forecast(con, capsys):
    on_time = pipeline.make_forecast(con, NOW)
    assert "WARNING" not in capsys.readouterr().out
    con.execute("DELETE FROM actuals WHERE hour_utc >= '2024-06-10'")  # ten days late
    forecast = pipeline.make_forecast(con, NOW)
    assert "2024-06-19 is incomplete" in capsys.readouterr().out
    assert forecast["actuals_until"].iloc[0] == pd.Timestamp("2024-06-09T23:00Z")
    assert np.allclose(forecast["solarcast_mw"], on_time["solarcast_mw"], atol=10)


# --- saving ------------------------------------------------------------------


def test_saved_forecasts_are_never_changed(con, tmp_path):
    path = tmp_path / "published" / "forecasts.csv"
    first = pipeline.make_forecast(con, NOW)
    assert pipeline.add_forecast(first, path)
    saved = path.read_bytes()

    assert not pipeline.add_forecast(first.assign(solarcast_mw=1.0), path)  # same day again
    assert path.read_bytes() == saved

    next_day = first.set_axis(first.index + pd.Timedelta(days=1)).rename_axis("hour_utc")
    # Another column order must not mix up the values.
    assert pipeline.add_forecast(next_day[next_day.columns[::-1]], path)
    assert path.read_bytes().startswith(saved)
    assert len(pipeline.read_forecasts(path)) == 48
    assert (pipeline.read_forecasts(path)["capacity_mw"] == 1000).all()


def test_map_weather_is_the_newest_one_with_the_radiation_moved_to_its_hour(con):
    hours = pd.date_range("2024-06-21", periods=24, freq="h", tz="UTC", name="hour_utc")
    settings = load_settings()
    con.execute("UPDATE weather_morning SET temperature_2m = 33")
    con.execute(
        "UPDATE weather_morning SET shortwave_radiation = 777 WHERE hour_utc = '2024-06-21 11:00'"
    )
    weather = pipeline.weather_for_map(con, hours, settings)
    assert len(weather) == 24 * len(settings.locations)
    assert (weather["temperature_2m"] == 33).all()
    # Stamped 11:00 by Open-Meteo = the hour that starts at 10:00.
    is_moved = weather["shortwave_radiation"] == 777
    assert (weather.loc[is_moved, "hour_utc"].dt.hour == 10).all() and is_moved.any()

    con.execute("DELETE FROM weather_morning WHERE hour_utc > '2024-06-21 05:00'")
    assert (pipeline.weather_for_map(con, hours, settings)["temperature_2m"] != 33).all()


# --- scoring -----------------------------------------------------------------


def _forecast_for(day: str, con) -> pd.DataFrame:
    hours = pd.date_range(day, periods=24, freq="h", tz="UTC", name="hour_utc")
    official = con.execute("SELECT * FROM official_forecast").df().set_index("hour_utc")
    return pd.DataFrame(
        {"solarcast_mw": official["solar_mw"].reindex(hours) + 10, "capacity_mw": 1000.0},
        index=hours,
    )


def test_only_days_with_actuals_are_scored(con):
    forecasts = pd.concat([_forecast_for("2024-06-19", con), _forecast_for("2024-06-21", con)])
    results, metrics = pipeline.score(con, forecasts, SETTINGS)
    assert metrics["day"].unique().tolist() == [dt.date(2024, 6, 19)]
    assert len(results) == 24
    errors = metrics.set_index("forecast")
    assert errors.loc["solarcast", "mae_mw"] == pytest.approx(10)
    assert errors.loc["solarcast", "nmae"] == pytest.approx(0.01)
    assert errors.loc["official", "mae_mw"] == 0


def test_a_day_with_a_missing_daylight_hour_waits(con):
    con.execute("DELETE FROM actuals WHERE hour_utc = '2024-06-19 10:00'")
    _, metrics = pipeline.score(con, _forecast_for("2024-06-19", con), SETTINGS)
    assert metrics.empty


# --- the whole job -----------------------------------------------------------


class _Clock(dt.datetime):
    """A clock that only moves when the job sleeps."""

    time = dt.datetime(2024, 6, 20, 5, 30, tzinfo=dt.UTC)

    @classmethod
    def now(cls, tz=None):
        return cls.time


@pytest.fixture
def asked(monkeypatch) -> list[tuple[str, dt.date]]:
    """Run fetch_morning_runs() without internet: what it asked for, and when."""
    calls = []
    monkeypatch.setattr(_Clock, "time", _Clock.time)
    monkeypatch.setattr(pipeline.dt, "datetime", _Clock)
    monkeypatch.setattr(
        pipeline.time,
        "sleep",
        lambda seconds: setattr(_Clock, "time", _Clock.time + dt.timedelta(seconds=seconds)),
    )
    days = [dt.date(2024, 6, 21), dt.date(2024, 6, 20)]
    monkeypatch.setattr(morning_run, "missing_days", lambda until: days)
    return calls


def _fetch_day(calls: list, arrives: str):
    """A download in which the run for 21 June arrives at `arrives`; 20 June never does."""

    def fetch_day(day, settings):
        clock = f"{_Clock.time:%H:%M}"
        calls.append((clock, day.day))
        if day.day == 20 or clock < arrives:
            raise _http.BadRequestError("run is not available")

    return fetch_day


def test_the_job_waits_for_the_newest_weather(monkeypatch, asked):
    monkeypatch.setattr(morning_run, "fetch_day", _fetch_day(asked, arrives="05:50"))
    pipeline.fetch_morning_runs(dt.date(2024, 6, 20), SETTINGS)
    assert [clock for clock, day in asked if day == 21] == [
        "05:30", "05:35", "05:40", "05:45", "05:50",
    ]  # fmt: skip
    assert asked[-1] == ("05:50", 20)  # a missing past day is asked for once, without waiting


def test_the_job_stops_waiting_in_time(monkeypatch, asked):
    monkeypatch.setattr(morning_run, "fetch_day", _fetch_day(asked, arrives="09:00"))
    pipeline.fetch_morning_runs(dt.date(2024, 6, 20), SETTINGS)
    assert asked[-1][0] == "07:15"


def test_fetch_asks_for_the_day_after_tomorrow(monkeypatch):
    asked = {}
    power = storage.power_source(SETTINGS)
    monkeypatch.setattr(
        power, "fetch_range_chunked", lambda fn, kind, start, end, s: asked.update({kind: end})
    )
    monkeypatch.setattr(
        power, "fetch_and_cache_capacity", lambda s, refresh: asked.update(refresh=refresh)
    )
    monkeypatch.setattr(
        om, "fetch_range_chunked", lambda loc, start, end, s: asked.update(weather=end)
    )
    pipeline.fetch_latest(dt.date(2024, 6, 20), SETTINGS)
    today = dt.date(2024, 6, 20)
    assert asked == {
        "actuals": today,
        "official_forecast": today,
        "refresh": True,
        "weather": dt.date(2024, 6, 22),
    }


def test_missing_file_is_reported_without_retrying(monkeypatch):
    calls = []

    class Response:
        status_code, url = 404, "https://example.org/x.json"

    monkeypatch.setattr(_http.requests, "get", lambda *a, **k: calls.append(1) or Response())
    with pytest.raises(_http.NotFoundError):
        _http.get_with_retry("https://example.org/x.json", {})
    assert len(calls) == 1
