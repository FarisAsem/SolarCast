"""The dashboard must work with no data, with a forecast only, and with everything."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def published(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PUBLISHED_DIR", str(tmp_path))
    return tmp_path


def _write_forecast(folder: Path) -> pd.DatetimeIndex:
    hours = pd.date_range("2026-06-21", periods=24, freq="h", tz="UTC", name="hour_utc")
    pd.DataFrame(
        {
            "made_at": pd.Timestamp("2026-06-20T07:10Z"),
            "late": False,
            "actuals_until": pd.Timestamp("2026-06-19T22:00Z"),
            "capacity_mw": 100_000.0,
            "solarcast_mw": [0.0] * 11 + [40_000.0] + [0.0] * 12,
        },
        index=hours,
    ).to_csv(folder / "forecasts.csv")
    return hours


def _run() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    return app


def _bars(app: AppTest) -> list[list[tuple[str, str]]]:
    """Name and value of every bar, one list per group of bars."""
    row = r'<span>([^<]+)</span><span class="value">([^<]+)</span>'
    groups = [re.findall(row, block.value) for block in app.markdown]
    return [group for group in groups if group]


def test_page_without_any_data(published):
    assert "No forecast" in _run().info[0].value


def test_first_day_shows_the_forecast_in_german_time(published):
    _write_forecast(published)
    # The daily job writes empty tables until the first day can be scored.
    (published / "results.csv").write_text("hour_utc,actual_mw\n")
    (published / "metrics.csv").write_text("day,forecast,mae_mw,nmae\n")
    app = _run()
    assert app.header[0].value == "Sunday, 21 June"
    assert [metric.value for metric in app.metric] == ["40 GWh", "40.0 GW", "40%"]
    assert "13:00" in app.metric[1].label  # 11:00 UTC in summer
    assert "The last forecasts" not in [header.value for header in app.header]


def test_scored_days_show_the_average_error(published):
    hours = _write_forecast(published)
    names = ["persistence", "seasonal_naive", "official", "solarcast"]
    columns = {f"{name}_mw": 1.0 for name in ["actual", *names]}
    pd.DataFrame(columns, index=hours).to_csv(published / "results.csv")
    pd.DataFrame(
        [
            {"day": day, "forecast": name, "mae_mw": error * (i + 1), "nmae": 0.01}
            for day, error in [("2026-06-20", 1000), ("2026-06-21", 2000)]
            for i, name in enumerate(names)
        ]
    ).to_csv(published / "metrics.csv", index=False)
    app = _run()
    assert _bars(app)[0] == [  # the best one first
        ("Same as the last full day", "1.50 GW"),
        ("Official forecast", "4.50 GW"),
        ("SolarCast", "6.00 GW"),
    ]
    assert any("over 2 days. Too early to judge" in block.value for block in app.markdown)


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


def test_headline_compares_with_the_last_full_day(backtest):
    text = " ".join(block.value for block in _run().markdown)
    assert "50% smaller" in text  # (1,000 + 15,000 + 2,000) / 3 = 6,000 against 12,000 MW


def test_forecast_is_compared_with_the_same_time_last_year(backtest):
    _write_forecast(backtest)
    # 40 GWh against (40 + 60 + 20) / 3 = 40 GWh per day last year.
    assert any("About as much" in block.value for block in _run().markdown)


def test_buttons_and_date_field_choose_the_day(backtest):
    app = _run()
    assert app.date_input[0].value == dt.date(2025, 6, 22)  # the day with the median error
    buttons = {button.label: button for button in app.button}
    app = buttons["Biggest miss"].click().run()
    assert app.subheader[0].value == "Saturday, 21 June 2025"
    assert any("60 GWh" in b.value and "50% too low" in b.value for b in app.markdown)
    app = app.date_input[0].set_value(dt.date(2025, 6, 20)).run()
    assert not app.exception
    assert app.subheader[0].value == "Friday, 20 June 2025"
    assert ("SolarCast", "1.00 GW") in _bars(app)[-1]
