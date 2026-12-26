"""Tests for the level correction in models/blend.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarcast.models import blend


@pytest.fixture
def forecast() -> pd.Series:
    """40 equal days of sunshine."""
    hours = pd.date_range("2024-06-01", periods=40 * 24, freq="h", tz="UTC")
    return pd.Series(np.clip(np.sin((hours.hour - 4) / 16 * np.pi), 0, None), index=hours)


def test_generation_from_the_day_before_or_later_cannot_change_the_correction(forecast):
    actual = forecast * 0.8
    before = blend.correct_level(forecast, actual).loc["2024-06-30"]
    actual.loc["2024-06-29":] = 99.0
    assert blend.correct_level(forecast, actual).loc["2024-06-30"].equals(before)


def test_unknown_generation_gives_the_same_result_as_in_the_backtest(forecast):
    actual = forecast * 0.8
    backtest = blend.correct_level(forecast, actual).loc["2024-06-30"]
    live = blend.correct_level(forecast, actual.loc[:"2024-06-28"]).loc["2024-06-30"]
    assert live.equals(backtest)


def test_forecasts_that_were_too_high_are_lowered_but_not_completely(forecast):
    corrected = blend.correct_level(forecast, forecast * 0.8)
    # 21 days at 80% and 10 neutral days at 100%.
    expected = (21 * 0.8 + 10) / 31
    assert corrected.iloc[-12] == pytest.approx(forecast.iloc[-12] * expected)
    assert corrected.loc["2024-06-02"].equals(forecast.loc["2024-06-02"])  # nothing known yet


def test_correct_forecasts_stay_as_they_are(forecast):
    assert np.allclose(blend.correct_level(forecast, forecast), forecast)


def test_a_missing_hour_does_not_count_as_an_error(forecast):
    actual = forecast.copy()
    actual.loc["2024-06-20 08:00":"2024-06-20 14:00"] = np.nan
    assert np.allclose(blend.correct_level(forecast, actual), forecast)
