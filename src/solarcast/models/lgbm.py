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

import pandas as pd
from lightgbm import LGBMRegressor

from solarcast import storage
from solarcast.baselines import build_baseline_frame
from solarcast.evaluate import BASELINES, capacity_for_hours, print_scores, walk_forward
from solarcast.features import TARGET, load_model_data

# Common starting values, not tuned. Any tuning must use months *before* the
# test months, otherwise the test results are no longer honest.
PARAMS = {
    "n_estimators": 500,  # number of trees
    "learning_rate": 0.05,  # how much of the remaining error each tree corrects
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


def main() -> None:
    """Walk-forward over the last 12 months, scored next to the baselines."""
    if not storage.DB_PATH.exists():
        raise SystemExit("No database yet. Run first: python -m solarcast.backfill")

    con = storage.connect(read_only=True)
    try:
        data = load_model_data(con)
        frame = build_baseline_frame(con)
        capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    finally:
        con.close()

    capacity_factor = walk_forward(data, TARGET, fit_predict)
    frame = frame.reindex(capacity_factor.index)
    frame["lgbm_mw"] = capacity_factor * capacity_for_hours(capacity, frame.index)
    print_scores(frame, capacity, [*BASELINES, "lgbm_mw"])


if __name__ == "__main__":
    main()
