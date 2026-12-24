"""Benchmark forecasts every model has to beat (PROJECT_PLAN.md section 7).

1. Persistence:     tomorrow's hour h = the last full day's hour h.
2. Seasonal naive:  tomorrow's hour h = mean of hour h over the last 7 full days.
3. Official:        the grid operators' day-ahead solar forecast (already in DuckDB).

Leakage rule (hard rule 3): a forecast for target day D is made
at ~08:00 UTC on D-1. At that moment D-1 is only 8 hours old, so the last
*complete* day of actuals is D-2, not D-1. Both naive baselines therefore
look back from D-2 (LAST_FULL_DAY_LAG_DAYS = 2). Using D-1 would quietly
give the baselines information our own model isn't allowed to have, and
make them look better than they could be in real use.

Hours are matched in UTC, not local time. The sun's position follows UTC
far more closely than the Berlin wall clock, which jumps an hour at DST.

All functions take and return pandas objects indexed by tz-aware UTC
hourly timestamps (hard rule 1). Baselines are in MW, the same unit as the
actuals; capacity growth over a 2-8 day lookback is negligible, so there's
no need to go through capacity factor here.
"""

from __future__ import annotations

import duckdb
import pandas as pd

LAST_FULL_DAY_LAG_DAYS = 2
SEASONAL_WINDOW_DAYS = 7


def _check_utc_index(series: pd.Series) -> None:
    index = series.index
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError("expected a tz-aware UTC DatetimeIndex (hard rule 1)")


def _lagged(actual_mw: pd.Series, days: int) -> pd.Series:
    """actual_mw moved `days` forward in time: value at t is actual(t - days).

    Shifts the *index* by a timedelta instead of shifting rows, so a gap in
    the data can't silently misalign hours.
    """
    return actual_mw.shift(freq=pd.Timedelta(days=days))


def persistence(actual_mw: pd.Series, target_index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Forecast for hour t = actual at t - 2 days (the last full day).

    `target_index` is the set of hours to forecast; defaults to the actuals'
    own index (for backtesting). Hours whose lookback is missing are NaN.
    """
    _check_utc_index(actual_mw)
    target_index = actual_mw.index if target_index is None else target_index
    forecast = _lagged(actual_mw, LAST_FULL_DAY_LAG_DAYS).reindex(target_index)
    return forecast.rename("persistence_mw")


def seasonal_naive(actual_mw: pd.Series, target_index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Forecast for hour t = mean of the same UTC hour over the 7 full days
    before the forecast is made (t - 2 days ... t - 8 days).

    Days missing from the window are skipped in the mean; the result is NaN
    only if all 7 are missing.
    """
    _check_utc_index(actual_mw)
    target_index = actual_mw.index if target_index is None else target_index
    lags = [
        _lagged(actual_mw, LAST_FULL_DAY_LAG_DAYS + k).reindex(target_index)
        for k in range(SEASONAL_WINDOW_DAYS)
    ]
    forecast = pd.concat(lags, axis=1).mean(axis=1)
    return forecast.rename("seasonal_naive_mw")


def load_hourly_series(con: duckdb.DuckDBPyConnection, table: str) -> pd.Series:
    """Read an [hour_utc, solar_mw] table from DuckDB as a UTC-indexed Series."""
    df = con.execute(f"SELECT hour_utc, solar_mw FROM {table} ORDER BY hour_utc").df()
    index = pd.DatetimeIndex(df["hour_utc"])
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return pd.Series(df["solar_mw"].to_numpy(), index=index, name="solar_mw")


def build_baseline_frame(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per hour with actual and all three baseline forecasts (MW).

    Columns: actual_mw, persistence_mw, seasonal_naive_mw, official_mw;
    indexed by hour_utc. Hours with no actual are dropped (nothing to score).
    This is the input evaluate.py scores; no metrics are computed here.
    """
    actual = load_hourly_series(con, "actuals")
    official = load_hourly_series(con, "official_forecast")

    frame = pd.DataFrame({"actual_mw": actual})
    frame["persistence_mw"] = persistence(actual)
    frame["seasonal_naive_mw"] = seasonal_naive(actual)
    frame["official_mw"] = official.reindex(frame.index)
    frame.index.name = "hour_utc"
    return frame.dropna(subset=["actual_mw"])
