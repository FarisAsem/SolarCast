"""The dashboard must work on day one, with no scores yet, and later with scores."""

from __future__ import annotations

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


def test_page_without_any_data(published):
    assert "No forecast" in _run().info[0].value


def test_first_day_shows_the_forecast_in_german_time(published):
    _write_forecast(published)
    # The daily job writes empty tables until the first day can be scored.
    (published / "results.csv").write_text("hour_utc,actual_mw\n")
    (published / "metrics.csv").write_text("day,forecast,mae_mw,nmae\n")
    app = _run()
    assert "Sunday, 21 June 2026" in app.header[0].value
    assert [metric.value for metric in app.metric] == ["40.0 GW", "40 GWh", "40%"]
    assert "13:00" in app.caption[0].value  # 11:00 UTC in summer
    assert "still waiting" in app.info[0].value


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
    values = {metric.label: metric.value for metric in _run().metric}
    assert values["SolarCast"] == "6,000 MW"
    assert values["Official forecast"] == "4,500 MW"
    assert values["Same as the last full day"] == "1,500 MW"
