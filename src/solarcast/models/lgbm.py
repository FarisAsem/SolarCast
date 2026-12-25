"""LightGBM: many small decision trees, built one after another.

Each new tree corrects the errors left by the ones before it. One model covers
all 24 hours, because the hour and the sun's height are features.

It learns the capacity factor, not MW. models/blend.py runs its backtest.
"""

from __future__ import annotations

import pandas as pd
from lightgbm import LGBMRegressor

from solarcast.features import TARGET

# Chosen by walk-forward on Dec 2024 - Nov 2025, the 12 months *before* the
# test months. Tuning on the test months would make their results dishonest.
PARAMS = {
    "objective": "mae",  # learn what we measure: absolute, not squared, errors
    "n_estimators": 500,  # number of trees
    "learning_rate": 0.05,  # how much of the remaining error each tree corrects
    # The next settings keep trees simple and different from each other, so
    # they learn patterns instead of memorising single hours.
    "num_leaves": 15,
    "min_child_samples": 100,  # each leaf must cover at least 100 hours
    "colsample_bytree": 0.5,  # each tree sees a random half of the features
    "subsample": 0.8,  # and a random 80% of the hours
    "subsample_freq": 1,
    "random_state": 42,
    "n_jobs": 2,  # CPU threads; with all of them, parallel runs block each other
    "verbose": -1,
}


def train(data: pd.DataFrame) -> LGBMRegressor:
    """Fit a model on rows of features plus the target column."""
    return LGBMRegressor(**PARAMS).fit(data.drop(columns=TARGET), data[TARGET])


def predict(model: LGBMRegressor, features: pd.DataFrame) -> pd.Series:
    """Capacity factor for each row. Trees can dip just below 0, so clip."""
    prediction = pd.Series(model.predict(features), index=features.index)
    return prediction.clip(lower=0)


def fit_predict(train_data: pd.DataFrame, test_features: pd.DataFrame) -> pd.Series:
    """Train, then predict: the form evaluate.walk_forward() expects."""
    return predict(train(train_data), test_features)
