"""SolarCast's forecast: LightGBM and the LSTM averaged, then corrected.

1. Average. Both models see the same features but work differently, so they
   make partly different mistakes, and the average cancels some of the error.
2. Level correction. If the forecasts of the last weeks were too high on
   average, the next one is lowered, and the other way round. This is needed
   because the level drifts: SMARD updates installed capacity once a year in
   one step, while panels are added all the time, and some plants are
   probably switched off when power prices are negative.

Run the backtest of all models, print the results and save them for the
dashboard (several minutes, most of it for the LSTM):

    python -m solarcast.models.blend
"""

from __future__ import annotations

import duckdb
import pandas as pd

from solarcast import storage
from solarcast.baselines import LAST_FULL_DAY_LAG_DAYS, build_baseline_frame
from solarcast.config import REPO_ROOT, load_settings
from solarcast.evaluate import (
    BASELINES,
    TEST_MONTHS,
    capacity_for_hours,
    daylight_mask,
    last_months,
    print_scores,
    score_by_month,
    walk_forward,
)
from solarcast.features import TARGET, load_model_data
from solarcast.models import lgbm, lstm

MODELS = ["lgbm_mw", "lstm_mw", "solarcast_mw"]
MONTHLY_PATH = REPO_ROOT / "published" / "backtest.csv"
HOURLY_PATH = REPO_ROOT / "published" / "backtest_hourly.csv"

# Chosen on Dec 2024 - Nov 2025, the 12 months before the test months.
# Values nearby give almost the same error.
LEVEL_DAYS = 21  # how many past days the correction looks at
NEUTRAL_DAYS = 10  # added as days without error, so that few days can't change much


def correct_level(forecast: pd.Series, actual: pd.Series) -> pd.Series:
    """Scale each day by how much was generated in the last weeks compared with the forecast.

    For target day D the newest day used is D-2, the last full day known when
    the forecast is made.
    """
    days = forecast.index.floor("D")
    known = pd.DataFrame({"actual": actual.reindex(forecast.index), "forecast": forecast}).dropna()
    daily = known.groupby(known.index.floor("D")).sum()
    daily = daily.reindex(pd.date_range(days.min(), days.max(), freq="D"))

    window = daily.rolling(LEVEL_DAYS, min_periods=1)
    recent = window.sum().shift(LAST_FULL_DAY_LAG_DAYS)
    neutral = NEUTRAL_DAYS * window["forecast"].mean().shift(LAST_FULL_DAY_LAG_DAYS)
    factor = (recent["actual"] + neutral) / (recent["forecast"] + neutral)
    return forecast * factor.fillna(1).reindex(days).to_numpy()


def forecast_months(data: pd.DataFrame, months: list[pd.Period]) -> pd.DataFrame:
    """Capacity factor from both models and combined, for each hour of `months`.

    The backtest and the daily job both use this. The first month only gives
    the level correction some errors to learn from: don't score it.
    """
    forecast = pd.DataFrame(
        {
            "lgbm": walk_forward(data, TARGET, lgbm.fit_predict, months),
            "lstm": walk_forward(data, TARGET, lstm.fit_predict, months),
        }
    )
    average = forecast.mean(axis=1, skipna=False)
    forecast["solarcast"] = correct_level(average, data[TARGET])
    return forecast


def backtest(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Walk-forward predictions in MW for the last 12 months.

    Returns build_baseline_frame's columns for those hours, plus MODELS.
    """
    data = load_model_data(con)
    months = last_months(data.index, TEST_MONTHS + 1)
    forecast = forecast_months(data, months)
    forecast = forecast[forecast.index >= months[1].to_timestamp().tz_localize("UTC")]

    capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    in_mw = forecast.mul(capacity_for_hours(capacity, forecast.index), axis=0).add_suffix("_mw")
    return build_baseline_frame(con).reindex(in_mw.index).join(in_mw)


def publish(frame: pd.DataFrame, capacity: pd.DataFrame) -> None:
    """Save the daylight hours and the monthly scores for the dashboard."""
    daylight = frame[daylight_mask(frame.index, load_settings().locations)].dropna()
    by_month = score_by_month(
        daylight, capacity_for_hours(capacity, daylight.index), [*BASELINES, *MODELS]
    )
    by_month[["mae_mw", "nmae"]].round(5).to_csv(MONTHLY_PATH, lineterminator="\n")
    hourly = daylight[["actual_mw", *BASELINES, "solarcast_mw"]].round().astype(int)
    hourly.to_csv(HOURLY_PATH, lineterminator="\n", date_format="%Y-%m-%d %H:%MZ")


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
    publish(frame, capacity)


if __name__ == "__main__":
    main()
