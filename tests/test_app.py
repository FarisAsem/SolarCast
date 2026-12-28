"""The dashboard must work with no data, with a forecast only, and with everything."""

from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app"
sys.path.insert(0, str(APP))
import tables  # noqa: E402

PAGES = ["forecast", "accuracy", "history", "method"]


@pytest.fixture
def published(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(tables, "PUBLISHED", tmp_path)
    return tmp_path


def _write_forecast(folder: Path, day: str = "2026-06-21") -> pd.DatetimeIndex:
    hours = pd.date_range(day, periods=24, freq="h", tz="UTC", name="hour_utc")
    pd.DataFrame(
        {
            "made_at": hours[0] - pd.Timedelta(hours=17),
            "late": False,
            "capacity_mw": 100_000.0,
            "lgbm_mw": [0.0] * 11 + [35_000.0] + [0.0] * 12,
            "lstm_mw": [0.0] * 11 + [45_000.0] + [0.0] * 12,
            "solarcast_mw": [0.0] * 11 + [40_000.0] + [0.0] * 12,
        },
        index=hours,
    ).to_csv(folder / "forecasts.csv")
    return hours


def _write_weather(folder: Path, hours: pd.DatetimeIndex) -> None:
    places = pd.DataFrame(
        {"location": ["kiel", "munich"], "lat": [54.3, 48.1], "lon": [10.1, 11.6]}
    )
    weather = pd.DataFrame({"hour_utc": hours, "cloud_cover": 50.0, "temperature_2m": 20.0})
    weather = weather.merge(places, how="cross")
    weather["shortwave_radiation"] = weather["location"].map({"kiel": 100.0, "munich": 200.0})
    weather.to_csv(folder / "weather.csv", index=False)


@pytest.fixture
def backtest(published) -> Path:
    """Three days in June 2025 with 2 daylight hours each. On the 21st SolarCast is far off."""
    rows = []
    for day, actual, solarcast in [(20, 20_000, 21_000), (21, 30_000, 15_000), (22, 10_000, 8_000)]:
        for hour in (10, 11):
            rows.append(
                {
                    "hour_utc": f"2025-06-{day} {hour}:00Z",
                    "actual_mw": actual,
                    "persistence_mw": actual + 12_000,
                    "seasonal_naive_mw": actual + 12_000,
                    "official_mw": actual + 500,
                    "solarcast_mw": solarcast,
                }
            )
    pd.DataFrame(rows).to_csv(published / "backtest_hourly.csv", index=False)
    return published


def _open(page: str) -> AppTest:
    app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()
    app = app.switch_page(f"views/{page}.py").run()
    assert not app.exception
    return app


def _text(app: AppTest) -> str:
    return " ".join(block.value for block in [*app.markdown, *app.caption])


def _stats(app: AppTest) -> dict[str, tuple[str, str]]:
    """Key figures as {label: (value, note)}."""
    cell = r'class="label">([^<]*)</div><div class="value">([^<]*)</div><div class="note">([^<]*)<'
    return {label: (value, note) for label, value, note in re.findall(cell, _text(app))}


def _bars(app: AppTest) -> list[list[tuple[str, str]]]:
    """Name and value of every bar, one list per group of bars."""
    row = r'<span>([^<]+)</span><span class="value">([^<]+)</span>'
    groups = [re.findall(row, block.value) for block in app.markdown]
    return [group for group in groups if group]


# --- pages ---------------------------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_without_any_data(published, page):
    assert len(_open(page).title) == 1


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_with_the_published_files(page):
    _open(page)


def test_first_day_shows_the_forecast_in_german_time(published):
    _write_forecast(published)
    # The daily job writes empty tables until the first day can be scored.
    (published / "results.csv").write_text("hour_utc,actual_mw\n")
    (published / "metrics.csv").write_text("day,forecast,mae_mw,nmae\n")
    app = _open("forecast")
    assert app.header[0].value == "Sunday, 21 June"
    stats = _stats(app)
    assert stats["Expected solar energy"][0] == "40 GWh"
    assert stats["Highest hour (13:00)"][0] == "40.0 GW"  # 11:00 UTC in summer
    assert stats["Share of capacity"] == ("40%", "In that hour, of 100 GW installed")
    _open("accuracy")  # no scored day yet


def test_status_says_when_the_newest_forecast_is_missing(published):
    _write_forecast(published)
    assert "Out of date" in _text(_open("forecast"))
    _write_forecast(published, day=str(dt.datetime.now(dt.UTC).date() + dt.timedelta(days=1)))
    assert "Up to date" in _text(_open("forecast"))


def test_forecast_is_compared_with_the_same_time_last_year(backtest):
    _write_forecast(backtest)
    # 40 GWh against (40 + 60 + 20) / 3 = 40 GWh per day last year.
    assert _stats(_open("forecast"))["Compared with last year"][0] == "+0%"


def test_map_is_only_shown_for_the_day_of_the_forecast(published):
    hours = _write_forecast(published)
    _write_weather(published, hours)
    assert "Sunniest: Munich" in _text(_open("forecast"))
    _write_weather(published, hours - pd.Timedelta(days=1))
    assert "Sunniest" not in _text(_open("forecast"))


def test_accuracy_compares_all_forecasts(backtest):
    app = _open("accuracy")
    # (1 + 15 + 2) / 3 = 6 GW against 12 GW, and (1 - 15 - 2) / 3 = -5.33 GW on average.
    assert _stats(app)["Average error"][0] == "6.00 GW"
    assert _stats(app)["Error reduction"][0] == "50%"
    assert _stats(app)["Tendency"] == ("-5.33 GW", "Too low on average")
    assert _bars(app)[0][:2] == [("Official forecast", "0.50 GW"), ("SolarCast", "6.00 GW")]


def test_live_forecasts_show_the_average_error_and_a_log(published):
    hours = _write_forecast(published)
    names = ["persistence", "seasonal_naive", "official", "solarcast"]
    columns = {f"{name}_mw": 1000.0 for name in ["actual", *names]}
    pd.DataFrame(columns, index=hours).to_csv(published / "results.csv")
    pd.DataFrame(
        [
            {"day": day, "forecast": name, "mae_mw": error * (i + 1), "nmae": 0.01}
            for day, error in [("2026-06-20", 1000), ("2026-06-21", 2000)]
            for i, name in enumerate(names)
        ]
    ).to_csv(published / "metrics.csv", index=False)
    app = _open("accuracy")
    assert _bars(app)[0] == [  # the best one first
        ("Same as the last full day", "1.50 GW"),
        ("Official forecast", "4.50 GW"),
        ("SolarCast", "6.00 GW"),
    ]
    assert "Days scored so far: **2**. Too early to judge." in _text(app)
    row = app.dataframe[0].value.loc["21 Jun 2026"]
    assert row["On time"] == "Yes"
    assert (row["Forecast"], row["Reality"], row["Average error"]) == (
        "40 GWh",
        "24 GWh",
        "8.00 GW",
    )


def test_history_shows_a_day_a_week_or_a_month(backtest):
    app = _open("history")
    assert app.date_input[0].value == dt.date(2025, 6, 22)  # the day with the median error
    buttons = {button.label: button for button in app.button}
    app = buttons["Biggest miss"].click().run()
    assert app.subheader[0].value == "Saturday, 21 June 2025"
    assert _stats(app)["Real solar energy"][0] == "60 GWh"
    assert _stats(app)["SolarCast"] == ("30 GWh", "50% too low")

    app = app.button(key="earlier").click().run()
    assert app.subheader[0].value == "Friday, 20 June 2025"
    app = app.button(key="earlier").click().run()  # the test year starts here
    assert app.subheader[0].value == "Friday, 20 June 2025"

    app = app.segmented_control(key="length").set_value("Week").run()
    assert app.subheader[0].value == "16 June to 22 June 2025"
    app = app.segmented_control(key="length").set_value("Month").run()
    assert app.subheader[0].value == "June 2025"
    assert _stats(app)["Real solar energy"][0] == "120 GWh"
    assert not app.exception


# --- calculations ----------------------------------------------------------------


def _past(errors: np.ndarray, forecast: float | np.ndarray = 10.0) -> pd.DataFrame:
    hours = pd.date_range("2025-01-01", periods=len(errors), freq="h", tz="Europe/Berlin")
    table = pd.DataFrame({"solarcast": forecast}, index=hours)
    return table.assign(actual=table["solarcast"] + errors)


def test_likely_range_leaves_out_the_biggest_errors():
    past = _past(np.linspace(-5, 5, 101))
    bounds = tables.likely_range(pd.Series([10.0, 2.0, 0.0]), past, n_similar=101)
    assert bounds.loc[0].tolist() == pytest.approx([6.0, 14.0])  # 80% of -5 ... 5 is -4 ... 4
    assert bounds.loc[1].tolist() == pytest.approx([0.0, 6.0])  # power is never negative
    assert bounds.loc[2].tolist() == [0.0, 0.0]  # night


def test_likely_range_uses_past_forecasts_that_were_about_as_high():
    small, big = _past(np.full(50, 1.0), 5.0), _past(np.full(50, -9.0), 40.0)
    bounds = tables.likely_range(pd.Series([6.0]), pd.concat([small, big]), n_similar=50)
    assert bounds.loc[0].tolist() == pytest.approx([7.0, 7.0])


def test_range_check_never_uses_the_month_it_checks():
    """January is always 1 GW too low, February 9 GW: each month misses the other's range."""
    january, february = _past(np.full(48, 1.0)), _past(np.full(48, 9.0))
    february.index += pd.DateOffset(months=1)
    assert not tables.range_check(pd.concat([january, february])).any()
