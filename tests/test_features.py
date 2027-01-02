"""Tests for features.py: no leakage, correct alignment, sensible sun position."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from solarcast import features as ft
from solarcast.config import load_settings
from solarcast.ingest import open_meteo as om
from solarcast.storage import _write_table

LOCATIONS = load_settings().locations[:2]
FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _hours(start: str, days: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=24 * days, freq="1h", tz="UTC")


def _weather(hours: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = [
        pd.DataFrame(
            {"location": loc.name, "hour_utc": hours}
            | {var: rng.uniform(0, 100, len(hours)) for var in om.HOURLY_VARIABLES}
        )
        for loc in LOCATIONS
    ]
    return pd.concat(frames, ignore_index=True)


def _past(hours: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(np.random.default_rng(1).uniform(0, 1, len(hours)), index=hours)


def _features(weather: pd.DataFrame, past_mw: pd.Series, capacity=1.0) -> pd.DataFrame:
    hours = pd.DatetimeIndex(weather["hour_utc"].unique())
    return ft.build_features(weather, past_mw, pd.Series(capacity, index=hours), LOCATIONS)


# --- leakage -----------------------------------------------------------------


def test_generation_from_the_day_before_or_later_cannot_change_the_features():
    # The forecast for 12 June is made at 08:00 UTC on 11 June. Whatever
    # happens on 11 or 12 June must not be visible in its features.
    hours = _hours("2024-06-01", 12)
    weather, past = _weather(hours), _past(hours)
    before = _features(weather, past).loc["2024-06-12"]

    past.loc["2024-06-11":] = 99.0
    after = _features(weather, past).loc["2024-06-12"]

    pd.testing.assert_frame_equal(before, after)


def test_features_for_tomorrow_need_no_generation_from_today():
    hours = _hours("2024-06-01", 12)
    past = _past(hours).loc[:"2024-06-10"]  # nothing known for 11 and 12 June
    tomorrow = _features(_weather(hours), past).loc["2024-06-12"]

    assert tomorrow[["last_full_day", "last_7_full_days"]].notna().all().all()
    assert tomorrow["last_full_day"].tolist() == past.loc["2024-06-10"].tolist()


def test_target_is_not_among_the_features():
    hours = _hours("2024-06-01", 3)
    assert ft.TARGET not in _features(_weather(hours), _past(hours))


# --- generation that is published late ----------------------------------------

PAST_COLUMNS = ["yield_7d", "yield_30d", "last_full_day", "last_7_full_days"]


def test_late_generation_is_replaced_by_the_newest_full_day():
    hours = _hours("2024-06-01", 20)
    weather, past = _weather(hours), _past(hours)
    on_time = _features(weather, past)[PAST_COLUMNS]
    # Nothing known after 14 June, 10:00. So 13 June is the newest full day,
    # and every later forecast gets what 15 June would have got.
    late = _features(weather, past.loc[:"2024-06-14 10:00"])[PAST_COLUMNS]

    pd.testing.assert_frame_equal(late.loc[:"2024-06-15"], on_time.loc[:"2024-06-15"])
    for day in ("2024-06-16", "2024-06-20"):
        assert late.loc[day].to_numpy().tolist() == on_time.loc["2024-06-15"].to_numpy().tolist()


def test_a_day_with_only_night_hours_missing_is_complete():
    hours = _hours("2024-06-01", 12)
    weather, past = _weather(hours), _past(hours)
    result = _features(weather, past.loc[:"2024-06-10 20:00"]).loc["2024-06-12", "last_full_day"]
    assert result.iloc[:21].tolist() == past.loc["2024-06-10"].iloc[:21].tolist()
    assert result.iloc[21:].tolist() == [0, 0, 0]


# --- alignment ---------------------------------------------------------------


def test_only_preceding_hour_variables_move_one_hour_earlier():
    hours = _hours("2024-06-01", 1)
    weather = _weather(hours)
    munich = weather[weather["location"] == "munich"].set_index("hour_utc")
    result = ft.weather_features(weather)
    ten, eleven = hours[10], hours[11]

    assert result.loc[ten, "radiation_munich"] == munich.loc[eleven, "shortwave_radiation"]
    at_ten = weather[weather["hour_utc"] == ten]
    assert result.loc[ten, "temperature_2m"] == pytest.approx(at_ten["temperature_2m"].mean())
    assert result.loc[ten, "cloud_cover"] == pytest.approx(at_ten["cloud_cover"].mean())


def test_moved_radiation_agrees_with_the_sun_on_real_data(monkeypatch):
    monkeypatch.setattr(om, "LEAD_DAYS", 1)  # the saved real sample has 24-hour forecasts
    # Real Munich forecast for 1 June 2024: once aligned, there is radiation
    # only in hours where the sun is up.
    payload = json.loads((FIXTURES_DIR / "open_meteo_previous_runs.json").read_text())
    weather = om.parse_previous_runs(payload, LOCATIONS).rename(
        columns={"timestamp_utc": "hour_utc"}
    )
    radiation = ft.weather_features(weather)["radiation_munich"]
    elevation = ft.solar_features(radiation.index, LOCATIONS[:1])["solar_elevation"]
    assert (elevation[radiation > 0] > 0).all()


def test_older_weather_only_adds_its_own_columns():
    hours = _hours("2024-06-01", 3)
    weather, older, past = _weather(hours), _weather(hours, seed=5), _past(hours)
    capacity = pd.Series(1.0, index=hours)
    alone = ft.build_features(weather, past, capacity, LOCATIONS)
    both = ft.build_features(weather, past, capacity, LOCATIONS, older)
    only_older = ft.build_features(older, past, capacity, LOCATIONS)

    added = ["shortwave_radiation", "cloud_cover", "clear_sky_index"]
    assert list(both.columns) == [*alone.columns, *(f"{name}_48h" for name in added)]
    pd.testing.assert_frame_equal(both[alone.columns], alone)
    for name in added:  # moved by one hour in the same way
        pd.testing.assert_series_equal(both[f"{name}_48h"], only_older[name], check_names=False)


def test_mean_is_missing_if_one_location_is_missing():
    hours = _hours("2024-06-01", 1)
    weather = _weather(hours)
    gap = (weather["location"] == "munich") & (weather["hour_utc"] == hours[5])
    weather.loc[gap, "temperature_2m"] = np.nan
    temperature = ft.weather_features(weather)["temperature_2m"]
    assert temperature.isna().tolist() == [hour == 5 for hour in range(24)]


# --- snow and recent yield ---------------------------------------------------


def test_snow_adds_up_over_the_last_days():
    hours = _hours("2024-01-01", 10)
    snowfall = pd.Series(0.0, index=hours)
    snowfall.loc["2024-01-02T10:00Z"] = 2.0
    snow = ft.snow_features(snowfall)
    assert snow.loc["2024-01-02T09:00Z"].tolist() == [0, 0]
    assert snow.loc["2024-01-05T09:00Z"].tolist() == [2, 2]
    assert snow.loc["2024-01-05T10:00Z"].tolist() == [0, 2]  # 3 days are over


def test_recent_yield_uses_full_days_up_to_two_days_before():
    hours = _hours("2024-06-01", 12)
    radiation = pd.Series(100.0, index=hours)
    generated = pd.Series(0.2, index=hours)
    generated.loc["2024-06-10"] = 0.9
    result = ft.recent_yield(radiation, generated)["yield_7d"]
    # 10 June is the last full day when 12 June is forecast, but not 11 June.
    assert result.loc["2024-06-11"].to_numpy() == pytest.approx(0.2 / 100)
    assert result.loc["2024-06-12"].to_numpy() == pytest.approx((6 * 0.2 + 0.9) / 7 / 100)


def test_new_capacity_figure_does_not_look_like_a_change_of_the_panels():
    # Capacity is updated from 1000 to 1250 MW on 10 June, with steady generation.
    hours = _hours("2024-06-01", 15)
    capacity = np.where(hours < pd.Timestamp("2024-06-10", tz="UTC"), 1000.0, 1250.0)
    result = _features(_weather(hours), pd.Series(500.0, index=hours), capacity)
    for column in ["last_full_day", "last_7_full_days"]:
        assert (result.loc["2024-06-09", column] == 0.5).all()
        assert (result.loc["2024-06-10":, column] == 0.4).all()  # at once, not after days


# --- sun and calendar --------------------------------------------------------


def test_sun_is_down_at_night_and_highest_around_noon():
    solar = ft.solar_features(_hours("2024-06-21", 1), LOCATIONS)
    assert solar["solar_elevation"].iloc[0] < 0
    assert solar["clear_sky_radiation"].iloc[0] == 0
    assert solar["solar_elevation"].idxmax().hour == 11  # 11:00-12:00 UTC
    assert 60 < solar["solar_elevation"].max() < 66
    assert 800 < solar["clear_sky_radiation"].max() < 1000


def test_clear_sky_index_is_missing_when_the_sun_is_too_low():
    hours = _hours("2024-06-05", 1)
    result = _features(_weather(hours), _past(_hours("2024-06-01", 3)))
    low_sun = result["clear_sky_radiation"] <= ft.MIN_CLEAR_SKY
    assert low_sun.any()
    assert result.loc[low_sun, "clear_sky_index"].isna().all()
    assert result.loc[~low_sun, "clear_sky_index"].iloc[:-1].between(0, 1.5).all()


def test_weekend_follows_the_german_calendar():
    # Friday 7 June 2024, 22:00 UTC is already Saturday in Germany.
    hours = pd.DatetimeIndex(["2024-06-07T21:00Z", "2024-06-07T22:00Z", "2024-06-09T22:00Z"])
    assert ft.calendar_features(hours)["is_weekend"].tolist() == [0, 1, 0]


# --- loading from DuckDB -----------------------------------------------------


def test_load_model_data_joins_everything_and_drops_unusable_hours():
    hours = _hours("2024-06-01", 12)
    settings = load_settings()
    weather = pd.concat(
        [
            _weather(hours).query("location == 'munich'").assign(location=loc.name)
            for loc in settings.locations
        ]
    )
    weather.loc[weather["hour_utc"] < hours[36], om.HOURLY_VARIABLES] = np.nan  # archive start

    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")
    _write_table(con, "weather_da", weather)
    _write_table(con, "weather_morning", weather)
    _write_table(con, "actuals", pd.DataFrame({"hour_utc": hours, "solar_mw": 500.0}))
    month = pd.to_datetime(["2024-06-01"], utc=True)
    _write_table(con, "capacity", pd.DataFrame({"month": month, "installed_mw": [1000.0]}))

    data = ft.load_model_data(con)

    assert (data[ft.TARGET] == 0.5).all()
    # The first usable radiation value (12:00) covers 11:00-12:00, but
    # temperature starts at 12:00. The last hour has no radiation.
    assert data.index[0] == hours[36]
    assert data.index[-1] == hours[-2]
