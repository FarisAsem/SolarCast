"""SolarCast's forecast: the average of LightGBM and the LSTM.

Both models see the same features but work differently, so they make partly
different mistakes. Where one is too high and the other too low, the average
cancels some of the error. A plain 50/50 average has nothing to tune.

Run the backtest of all models, print the results and save the monthly scores
for the dashboard (several minutes, most of it for the LSTM):

    python -m solarcast.models.blend
"""

from __future__ import annotations

import duckdb
import pandas as pd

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
from solarcast.models import lgbm, lstm

MODELS = ["lgbm_mw", "lstm_mw", "solarcast_mw"]
MONTHLY_PATH = REPO_ROOT / "published" / "backtest.csv"


def combine(lgbm_forecast: pd.Series, lstm_forecast: pd.Series) -> pd.Series:
    """The average of both forecasts."""
    return (lgbm_forecast + lstm_forecast) / 2


def backtest(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Walk-forward predictions in MW for the last 12 months.

    Returns build_baseline_frame's columns for those hours, plus MODELS.
    """
    data = load_model_data(con)
    predictions = pd.DataFrame(
        {
            "lgbm_mw": walk_forward(data, TARGET, lgbm.fit_predict),
            "lstm_mw": walk_forward(data, TARGET, lstm.fit_predict),
        }
    )
    predictions["solarcast_mw"] = combine(predictions["lgbm_mw"], predictions["lstm_mw"])
    capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    in_mw = predictions.mul(capacity_for_hours(capacity, predictions.index), axis=0)
    return build_baseline_frame(con).reindex(in_mw.index).join(in_mw)


def main() -> None:
    """Print the scores next to the baselines and save the results."""
    if not storage.DB_PATH.exists():
        raise SystemExit("No database yet. Run first: python -m solarcast.backfill")

    con = storage.connect(read_only=True)
    try:
        frame = backtest(con)
        capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    finally:
        con.close()
    print_scores(frame, capacity, [*BASELINES, *MODELS])

    frame.to_parquet(storage.BACKTEST_PATH)  # read by the charts and the error analysis
    daylight = frame[daylight_mask(frame.index, load_settings().locations)]
    by_month = score_by_month(
        daylight, capacity_for_hours(capacity, daylight.index), [*BASELINES, *MODELS]
    )
    by_month[["mae_mw", "nmae"]].round(5).to_csv(MONTHLY_PATH, lineterminator="\n")


if __name__ == "__main__":
    main()
