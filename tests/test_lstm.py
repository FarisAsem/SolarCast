"""Tests for the LSTM on a small made-up dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarcast.features import TARGET
from solarcast.models import lstm


@pytest.fixture(autouse=True)
def quick_training(monkeypatch):
    monkeypatch.setattr(lstm, "N_NETWORKS", 2)
    monkeypatch.setattr(lstm, "UNITS", 16)
    monkeypatch.setattr(lstm, "LEARNING_RATE", 0.01)


def _data(days: int = 80) -> pd.DataFrame:
    """Generation follows the sun, dimmed by a cloud cover that changes daily."""
    hours = pd.date_range("2024-05-01", periods=days * 24, freq="h", tz="UTC")
    sun = np.clip(np.sin((hours.hour - 4) / 16 * np.pi), 0, None)
    cloud = np.repeat(np.random.default_rng(0).uniform(0, 1, days), 24)
    return pd.DataFrame({"sun": sun, "cloud": cloud, TARGET: 0.6 * sun * (1 - cloud)}, index=hours)


def test_sequences_keep_hours_in_order_and_fill_gaps_with_the_average():
    data = _data(3)[["sun", "cloud"]].iloc[5:]  # the first day starts at 05:00
    data.iloc[30, 1] = np.nan
    mean, std = data.mean(), data.std()
    x = lstm.to_sequences(data, mean, std)
    assert x.shape == (3, 24, 2)
    assert (x[0, :5] == 0).all()  # missing hours
    assert x[1, 11, 1] == 0  # row 30 = second day, 11:00
    assert x[2, 12, 0] == pytest.approx((data["sun"].iloc[-12] - mean["sun"]) / std["sun"])


def test_learns_the_pattern_and_returns_one_value_per_row():
    data = _data()
    test = data.iloc[-5 * 24 + 7 :]  # doesn't start at midnight
    prediction = lstm.fit_predict(data.iloc[: -5 * 24], test.drop(columns=TARGET))
    assert prediction.index.equals(test.index)
    assert prediction.between(0, 1).all()
    assert (prediction - test[TARGET]).abs().mean() < 0.05


def test_hours_without_a_target_are_ignored(monkeypatch):
    """The value of a gap must not matter, only that it is a gap."""
    weights = []

    def fake_fit(self, x, y, sample_weight, **kwargs):
        weights.append(sample_weight)
        assert not np.isnan(y).any()

    monkeypatch.setattr(lstm.keras.Sequential, "fit", fake_fit)
    data = _data(20)
    lstm.train(data.drop(data.index[30]))  # second day, 06:00
    assert weights[0][1, 6] == 0
    assert weights[0].sum() == 20 * 24 - 1


def test_same_data_gives_the_same_model(monkeypatch):
    monkeypatch.setattr(lstm, "EPOCHS", 2)
    data = _data(30)
    first, second = (lstm.train(data) for _ in range(2))
    features = data.drop(columns=TARGET)
    pd.testing.assert_series_equal(lstm.predict(first, features), lstm.predict(second, features))
    # The networks inside one model do differ, otherwise averaging is pointless.
    x = lstm.to_sequences(features, first.mean, first.std)
    a, b = (network(x, training=False) for network in first.networks)
    assert not np.allclose(a, b)
