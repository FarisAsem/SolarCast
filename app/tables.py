"""Reads the files in published/ and does the small calculations for the pages.

All power values are in GW and all times in German time.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PUBLISHED = Path(os.environ.get("PUBLISHED_DIR", Path(__file__).parents[1] / "published"))
BERLIN = "Europe/Berlin"
SEASON_DAYS = 10  # "this time of year" = up to 10 days before or after
RANGE_SHARE = 0.8  # the likely range should hold the real value 8 out of 10 times
SIMILAR_HOURS = 300  # it is taken from this many past forecasts ...
SIMILAR_DAYS = 60  # ... or, for the energy of a whole day, from this many


@dataclass
class Data:
    """Everything the daily job and the backtest have published. Tables can be empty."""

    forecasts: pd.DataFrame  # one row per forecast hour
    results: pd.DataFrame  # past forecast hours next to what happened
    metrics: pd.DataFrame  # error per scored day and forecast
    weather: pd.DataFrame  # weather behind the newest forecast, per place and hour
    backtest: pd.DataFrame  # one test year, daylight hours only
    months: pd.DataFrame  # error per month of the test year, in % of the installed capacity


def _read(name: str, dates: list[str]) -> pd.DataFrame:
    path = PUBLISHED / name
    return pd.read_csv(path, parse_dates=dates) if path.exists() else pd.DataFrame()


def _by_hour(table: pd.DataFrame) -> pd.DataFrame:
    """Hours in German time as index, and MW columns as GW without the "_mw"."""
    if table.empty:
        return table
    table = table.set_index("hour_utc")
    table.index = table.index.tz_convert(BERLIN).rename("hour")
    power = table.columns[table.columns.str.endswith("_mw")]
    table[power] = table[power] / 1000
    return table.rename(columns=lambda name: name.removesuffix("_mw"))


def load() -> Data:
    months = _read("backtest.csv", ["month"])
    if not months.empty:
        months = months.pivot(index="month", columns="forecast", values="nmae") * 100
    metrics = _read("metrics.csv", ["day"])
    if not metrics.empty:
        metrics = metrics.pivot(index="day", columns="forecast", values="mae_mw") / 1000
    return Data(
        forecasts=_by_hour(_read("forecasts.csv", ["hour_utc", "made_at"])),
        results=_by_hour(_read("results.csv", ["hour_utc"])),
        metrics=metrics,
        weather=_by_hour(_read("weather.csv", ["hour_utc"])),
        backtest=_by_hour(_read("backtest_hourly.csv", ["hour_utc"])),
        months=months,
    )


# --- calculations --------------------------------------------------------------


def scores(hours: pd.DataFrame) -> pd.DataFrame:
    """Error measures per forecast in GW, the best one first."""
    error = hours.drop(columns="actual").sub(hours["actual"], axis=0)
    table = pd.DataFrame(
        {"mae": error.abs().mean(), "rmse": (error**2).mean() ** 0.5, "bias": error.mean()}
    )
    table["better"] = 1 - table["mae"] / table.loc["persistence", "mae"]
    return table.sort_values("mae")


def same_time_last_year(backtest: pd.DataFrame, day: dt.date) -> pd.Series:
    """Average generation per German hour around the same date in the backtest."""
    if backtest.empty:
        return pd.Series(0.0, index=range(24))
    distance = abs(backtest.index.day_of_year - day.timetuple().tm_yday)
    nearby = backtest[(distance <= SEASON_DAYS) | (distance >= 365 - SEASON_DAYS)]
    n_days = max(len(set(nearby.index.date)), 1)
    # The backtest has no night hours, so a missing hour means zero.
    by_hour = nearby["actual"].groupby(nearby.index.hour).sum() / n_days
    return by_hour.reindex(range(24), fill_value=0.0)


def likely_range(forecast: pd.Series, past: pd.DataFrame, n_similar: int) -> pd.DataFrame:
    """The range that holds the real value in about 8 out of 10 cases.

    For every forecast value, take the `n_similar` past forecasts closest to
    it and look at how far off they were. Leaving out the 10% that were most
    too high and the 10% that were most too low gives the range.
    """
    past_forecast, error = past["solarcast"].to_numpy(), (past["actual"] - past["solarcast"])
    tail = (1 - RANGE_SHARE) / 2
    rows = []
    for value in forecast:
        similar = np.argsort(abs(past_forecast - value), kind="stable")[:n_similar]
        low, high = np.quantile(error.to_numpy()[similar], [tail, 1 - tail])
        rows.append((max(value + low, 0.0), value + high))
    table = pd.DataFrame(rows, index=forecast.index, columns=["low", "high"])
    table[forecast == 0] = 0.0  # night
    return table


@st.cache_data(show_spinner=False)
def range_check(backtest: pd.DataFrame) -> pd.Series:
    """Was the real value inside the range? One True or False per hour of the backtest.

    Fair test: the range for a month only uses the errors of the other months.
    """
    months = backtest.index.month
    inside = []
    for month in months.unique():
        hours, others = backtest[months == month], backtest[months != month]
        if others.empty:
            return pd.Series(dtype=bool)
        bounds = likely_range(hours["solarcast"], others, SIMILAR_HOURS)
        inside.append(hours["actual"].between(bounds["low"], bounds["high"]))
    return pd.concat(inside).sort_index()


def without_night(lines: pd.DataFrame) -> pd.DataFrame:
    """Leave out the dark hours, but keep one hour of zero on each side."""
    generating = lines.max(axis=1).gt(0)
    before = generating.shift(-1, fill_value=False)
    after = generating.shift(1, fill_value=False)
    return lines[generating | before | after]


def with_night(hours: pd.DataFrame) -> pd.DataFrame:
    """Add the dark hours, which the backtest leaves out, as zeros."""
    start, end = hours.index[0].normalize(), hours.index[-1].normalize() + pd.DateOffset(days=1)
    every_hour = pd.date_range(start, end, freq="h", inclusive="left", name=hours.index.name)
    return hours.reindex(every_hour, fill_value=0.0)


def long_date(day: pd.Timestamp | dt.date, year: bool = True) -> str:
    return f"{day:%A}, {day.day} {day:%B}" + (f" {day:%Y}" if year else "")
