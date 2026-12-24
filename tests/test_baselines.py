"""Tests for baselines.py: correct lags, no leakage, UTC handling.

Synthetic hourly series are fine here: these test pure time-shifting logic,
not API parsing (that's test_ingest.py with real fixtures).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from solarcast.baselines import build_baseline_frame, persistence, seasonal_naive
from solarcast.storage import _write_table


def _daily_constant_series(n_days: int, start: str = "2024-06-01") -> pd.Series:
    """Every hour of day i has value i, so lags are easy to read off."""
    index = pd.date_range(start, periods=24 * n_days, freq="1h", tz="UTC")
    return pd.Series(np.repeat(np.arange(n_days, dtype=float), 24), index=index)


def test_persistence_uses_day_minus_two():
    actual = _daily_constant_series(5)
    forecast = persistence(actual)

    # Day index 4 (2024-06-05) should get day index 2's values.
    assert (forecast.loc["2024-06-05"] == 2.0).all()
    # First two days have nothing to look back on.
    assert forecast.loc["2024-06-01":"2024-06-02"].isna().all()


def test_persistence_matches_same_utc_hour():
    index = pd.date_range("2024-06-01", periods=24 * 3, freq="1h", tz="UTC")
    actual = pd.Series(index.hour.astype(float), index=index)
    forecast = persistence(actual)
    day3 = forecast.loc["2024-06-03"]
    assert day3.tolist() == list(range(24))


def test_seasonal_naive_is_mean_of_days_minus_2_to_minus_8():
    actual = _daily_constant_series(12)
    forecast = seasonal_naive(actual)

    # Day 10 -> mean of days 2..8 = 5.0
    assert np.allclose(forecast.loc["2024-06-11"], 5.0)


def test_seasonal_naive_skips_missing_days_in_window():
    actual = _daily_constant_series(12)
    actual = actual.drop(actual.loc["2024-06-03"].index)  # remove day 2
    forecast = seasonal_naive(actual)

    # Day 10 -> mean of days 3..8 = 5.5 (day 2 missing, not treated as 0)
    assert np.allclose(forecast.loc["2024-06-11"], 5.5)


@pytest.mark.parametrize("baseline", [persistence, seasonal_naive])
def test_no_leakage_from_day_minus_one_or_target_day(baseline):
    # A forecast for day D is made at ~08:00 UTC on D-1, so changing the
    # actuals of D-1 or D itself must not change the forecast for D.
    actual = _daily_constant_series(12)
    target_day = "2024-06-12"
    before = baseline(actual).loc[target_day]

    tampered = actual.copy()
    tampered.loc["2024-06-11":"2024-06-12"] = 9999.0
    after = baseline(tampered).loc[target_day]

    pd.testing.assert_series_equal(before, after)


def test_forecast_for_future_target_index():
    # Daily-pipeline use: forecast hours beyond the last actual.
    actual = _daily_constant_series(3)  # days 0..2 = Jun 1..3
    tomorrow = pd.date_range("2024-06-05", periods=24, freq="1h", tz="UTC")
    forecast = persistence(actual, target_index=tomorrow)
    assert (forecast == 2.0).all()  # Jun 3 is D-2 for Jun 5


def test_rejects_non_utc_index():
    index = pd.date_range("2024-06-01", periods=48, freq="1h", tz="Europe/Berlin")
    with pytest.raises(ValueError, match="UTC"):
        persistence(pd.Series(1.0, index=index))


def test_build_baseline_frame_from_duckdb():
    hours = pd.date_range("2024-06-01", periods=24 * 4, freq="1h", tz="UTC")
    actuals = pd.DataFrame({"hour_utc": hours, "solar_mw": 100.0})
    official = pd.DataFrame({"hour_utc": hours, "solar_mw": 90.0})

    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")
    _write_table(con, "actuals", actuals)
    _write_table(con, "official_forecast", official)

    frame = build_baseline_frame(con)

    assert list(frame.columns) == [
        "actual_mw",
        "persistence_mw",
        "seasonal_naive_mw",
        "official_mw",
    ]
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2024-06-01T00:00", tz="UTC")
    assert (frame["official_mw"] == 90.0).all()
    assert (frame.loc["2024-06-03":, "persistence_mw"] == 100.0).all()
