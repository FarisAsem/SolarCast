"""Tests for models/lgbm.py on small made-up data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from solarcast.evaluate import last_months, walk_forward
from solarcast.features import TARGET
from solarcast.models import lgbm


@pytest.fixture
def data() -> pd.DataFrame:
    """Three months in which the capacity factor is simply radiation / 1000."""
    hours = pd.date_range("2024-06-01", "2024-08-31 23:00", freq="1h", tz="UTC")
    radiation = np.random.default_rng(0).uniform(0, 800, len(hours))
    return pd.DataFrame({"shortwave_radiation": radiation, TARGET: radiation / 1000}, index=hours)


def test_model_learns_a_simple_relationship_in_walk_forward(data):
    prediction = walk_forward(data, TARGET, lgbm.fit_predict, last_months(data.index, 1))
    assert prediction.index[0] == pd.Timestamp("2024-08-01", tz="UTC")
    assert (prediction - data[TARGET].reindex(prediction.index)).abs().mean() < 0.01


def test_same_data_gives_the_same_model(data):
    features = data.drop(columns=TARGET)
    first, second = (lgbm.predict(lgbm.train(data), features) for _ in range(2))
    pd.testing.assert_series_equal(first, second)


def test_predictions_are_never_negative(data):
    data[TARGET] -= 0.4  # half of the targets are now below zero
    features = data.drop(columns=TARGET)
    model = lgbm.train(data)
    assert model.predict(features).min() < 0
    assert lgbm.predict(model, features).min() == 0


def test_missing_feature_values_are_allowed(data):
    # clear_sky_index is missing whenever the sun is low.
    data.loc[data.index[:100], "shortwave_radiation"] = np.nan
    prediction = lgbm.predict(lgbm.train(data), data.drop(columns=TARGET))
    assert prediction.notna().all()
