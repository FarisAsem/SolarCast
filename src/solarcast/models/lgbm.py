"""LightGBM: the main forecasting model (PROJECT_PLAN.md section 7).

LightGBM builds many small decision trees one after another; each new tree
corrects the errors left by the ones before it. One model covers all 24
hours, because the hour and the sun's height are features.

It learns the capacity factor (hard rule 4). Predictions are multiplied by
installed capacity to get MW.

Print the walk-forward results next to the baselines (about 20 seconds):

    python -m solarcast.models.lgbm
"""

from __future__ import annotations

import duckdb
import pandas as pd
from lightgbm import LGBMRegressor

from solarcast import storage
from solarcast.baselines import build_baseline_frame
from solarcast.config import REPO_ROOT, load_settings
from solarcast.evaluate import (
    BASELINES,
    capacity_for_hours,
    daylight_mask,
    print_scores,
    score_by_month,
    walk_forward,
)
from solarcast.features import TARGET, load_model_data

BACKTEST_PATH = REPO_ROOT / "published" / "backtest.csv"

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


def backtest(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Walk-forward predictions in MW for the last 12 months.

    Returns build_baseline_frame's columns for those hours, plus lgbm_mw.
    """
    capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    capacity_factor = walk_forward(load_model_data(con), TARGET, fit_predict)
    frame = build_baseline_frame(con).reindex(capacity_factor.index)
    frame["lgbm_mw"] = capacity_factor * capacity_for_hours(capacity, frame.index)
    return frame


def main() -> None:
    """Print the backtest scores next to the baselines and save them by month."""
    if not storage.DB_PATH.exists():
        raise SystemExit("No database yet. Run first: python -m solarcast.backfill")

    con = storage.connect(read_only=True)
    try:
        frame = backtest(con)
        capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    finally:
        con.close()
    forecasts = [*BASELINES, "lgbm_mw"]
    print_scores(frame, capacity, forecasts)

    # The dashboard shows these monthly scores.
    frame = frame[daylight_mask(frame.index, load_settings().locations)]
    by_month = score_by_month(frame, capacity_for_hours(capacity, frame.index), forecasts)
    by_month[["mae_mw", "nmae"]].round(5).to_csv(BACKTEST_PATH, lineterminator="\n")


if __name__ == "__main__":
    main()
