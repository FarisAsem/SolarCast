"""Metrics, daylight filter and walk-forward testing.

Three ideas keep the comparison between forecasts honest:

1. Daylight only: night hours are trivially zero, so including them would
   make every forecast look better than it is.
2. Same hours for everyone: an hour counts only if *every* forecast has a
   value for it. pandas skips NaN when averaging, so without this each
   forecast could silently be scored on a different set of hours.
3. Walk-forward: a model is always tested on a month that comes after all
   of its training data. Never a random split.

Print the baseline results table (needs the DuckDB built by the backfill):

    python -m solarcast.evaluate
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pvlib

from solarcast import storage
from solarcast.baselines import build_baseline_frame
from solarcast.config import Location, load_settings

BASELINES = ["persistence_mw", "seasonal_naive_mw", "official_mw"]
TEST_MONTHS = 12


# --- Metrics -----------------------------------------------------------------


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    """Mean absolute error in MW: the typical size of a miss."""
    return float((forecast - actual).abs().mean())


def rmse(actual: pd.Series, forecast: pd.Series) -> float:
    """Root mean squared error in MW: like MAE, but big misses weigh more."""
    return float(np.sqrt(((forecast - actual) ** 2).mean()))


def nmae(actual: pd.Series, forecast: pd.Series, capacity_mw: pd.Series) -> float:
    """Mean of (absolute error / installed capacity), as a fraction.

    Capacity keeps growing, so the same MW error is a smaller miss in 2026
    than in 2024. Dividing by capacity makes months and years comparable.
    """
    return float(((forecast - actual).abs() / capacity_mw).mean())


def skill(mae_model: float, mae_reference: float) -> float:
    """1 - model / reference: 1 = perfect, 0 = no better, negative = worse."""
    return 1 - mae_model / mae_reference


# --- Which hours count -------------------------------------------------------


def daylight_mask(hours: pd.DatetimeIndex, locations: tuple[Location, ...]) -> pd.Series:
    """True where the sun is above the horizon at any of the locations.

    Uses the sun's position, not "actual > 0": which hours count must not
    depend on the values being scored. `hours` marks the *start* of each hour,
    so the sun is checked at the middle of it (+30 min).
    """
    mid_hour = hours + pd.Timedelta(minutes=30)
    is_up = np.zeros(len(hours), dtype=bool)
    for loc in locations:
        position = pvlib.solarposition.get_solarposition(mid_hour, loc.lat, loc.lon)
        is_up |= position["elevation"].to_numpy() > 0
    return pd.Series(is_up, index=hours)


def capacity_for_hours(capacity: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.Series:
    """Monthly [month, installed_mw] table -> one capacity value per hour.

    Each hour gets the latest month that has started by then.
    """
    monthly = capacity.set_index("month")["installed_mw"].sort_index()
    return monthly.reindex(hours, method="ffill")


def _month_of(hours: pd.DatetimeIndex) -> pd.PeriodIndex:
    """UTC calendar month of each hour (periods can't hold a time zone)."""
    return hours.tz_localize(None).to_period("M")


# --- Scoring -----------------------------------------------------------------


def score_forecasts(
    frame: pd.DataFrame, capacity_mw: pd.Series, forecasts: list[str]
) -> pd.DataFrame:
    """One row of metrics per forecast column, all on the same hours.

    `frame` needs actual_mw, persistence_mw, official_mw and every column in
    `forecasts`. Filter it to daylight hours before calling this.
    """
    needed = list(dict.fromkeys(["actual_mw", "persistence_mw", "official_mw", *forecasts]))
    common = frame[needed].dropna()
    actual = common["actual_mw"]
    capacity = capacity_mw.reindex(common.index)

    mae_persistence = mae(actual, common["persistence_mw"])
    mae_official = mae(actual, common["official_mw"])

    rows = []
    for name in forecasts:
        mae_mw = mae(actual, common[name])
        rows.append(
            {
                "forecast": name.removesuffix("_mw"),
                "hours": len(common),
                "mae_mw": mae_mw,
                "rmse_mw": rmse(actual, common[name]),
                "nmae": nmae(actual, common[name], capacity),
                "skill_vs_persistence": skill(mae_mw, mae_persistence),
                "skill_vs_official": skill(mae_mw, mae_official),
            }
        )
    return pd.DataFrame(rows).set_index("forecast")


def score_by_month(
    frame: pd.DataFrame, capacity_mw: pd.Series, forecasts: list[str]
) -> pd.DataFrame:
    """score_forecasts for each calendar month, indexed by (month, forecast)."""
    scores = {
        str(month): score_forecasts(group, capacity_mw, forecasts)
        for month, group in frame.groupby(_month_of(frame.index))
    }
    return pd.concat(scores, names=["month"])


# --- Walk-forward ------------------------------------------------------------


def last_months(hours: pd.DatetimeIndex, n_months: int = TEST_MONTHS) -> list[pd.Period]:
    """The last n_months complete calendar months in `hours`.

    A month still in progress is left out, so running the daily pipeline
    doesn't change the backtest period every day. Two hours of tolerance,
    because the sources end a month at midnight in Germany, not in UTC.
    """
    months = sorted(_month_of(hours).unique())
    month_end = months[-1].end_time.tz_localize("UTC")
    if hours.max() < month_end - pd.Timedelta(hours=3):
        months = months[:-1]
    return months[-n_months:]


def walk_forward(
    data: pd.DataFrame,
    target: str,
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    months: list[pd.Period] | None = None,
) -> pd.Series:
    """Predict each month with a model trained only on the past.

    `months` defaults to the last 12 complete ones.

    For every test month, fit_predict(train, test) trains on `train` and
    returns one prediction per row of `test`. The target column is removed
    from `test`, so a model can't peek at the answers.

    Training stops one full day before the test month: the forecast for the
    1st is made at ~08:00 UTC on the day before, when that day's generation
    isn't known yet.
    """
    predictions = []
    for month in months or last_months(data.index):
        month_start = month.to_timestamp().tz_localize("UTC")
        train = data[data.index < month_start - pd.Timedelta(days=1)].dropna(subset=[target])
        test = data[_month_of(data.index) == month].drop(columns=target)
        if train.empty:
            raise ValueError(f"no training data before {month}; use fewer test months")
        prediction = fit_predict(train, test)
        predictions.append(pd.Series(np.asarray(prediction), index=test.index))
    return pd.concat(predictions)


# --- Results table -----------------------------------------------------------


def print_scores(frame: pd.DataFrame, capacity: pd.DataFrame, forecasts: list[str]) -> None:
    """Print scores overall and by month, for the daylight hours in `frame`."""
    frame = frame[daylight_mask(frame.index, load_settings().locations)]
    capacity_mw = capacity_for_hours(capacity, frame.index)

    print(f"Daylight hours, {frame.index[0]:%Y-%m-%d} to {frame.index[-1]:%Y-%m-%d} (UTC)\n")
    print(score_forecasts(frame, capacity_mw, forecasts).round(3).to_string())
    print("\nnMAE by month")
    by_month = score_by_month(frame, capacity_mw, forecasts)
    print(by_month["nmae"].unstack("forecast").round(4).to_string())


def main() -> None:
    """Print the three baselines' scores for the last 12 months."""
    if not storage.DB_PATH.exists():
        raise SystemExit("No database yet. Run first: python -m solarcast.backfill")

    con = storage.connect(read_only=True)
    try:
        frame = build_baseline_frame(con)
        capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    finally:
        con.close()

    # The baselines need no training, but models will be tested on these
    # months, so the baselines are scored on the same ones.
    frame = frame[_month_of(frame.index).isin(last_months(frame.index))]
    print_scores(frame, capacity, BASELINES)


if __name__ == "__main__":
    main()
