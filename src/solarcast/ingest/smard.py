"""SMARD client (Bundesnetzagentur): actuals, official day-ahead forecast, capacity.

Replaces Energy-Charts, whose API was down on 24 Dec 2026. The public
functions have the same names as in energy_charts.py, so storage.py and
backfill.py can use either one (`power_source` in config/settings.yaml).

SMARD has no official API documentation. These are the files its own charts
load, checked with live calls on 2026-12-24:

- URL: <base>/<series>/DE/<series>_DE_<resolution>_<start in ms>.json
- Hourly files hold one week each, starting Monday 00:00 Europe/Berlin.
- Each value covers the hour that *starts* at its timestamp, in MWh. Over
  one hour, MWh equals the average MW, so no conversion is needed.
- The series numbers were confirmed by their values: 125 matches the
  Energy-Charts official forecast to within 0.5 MW on 2024-06-01. 4068 has
  the same daily shape as the Energy-Charts actuals but is 6.7% higher on
  that day (reason unknown), so never mix the two sources.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from solarcast.config import REPO_ROOT, Settings, load_settings
from solarcast.ingest._cache import fetch_months
from solarcast.ingest._http import NotFoundError, get_with_retry

RAW_DIR = REPO_ROOT / "data" / "raw" / "smard"
BERLIN = "Europe/Berlin"

ACTUAL_SOLAR = 4068
FORECAST_SOLAR = 125
CAPACITY_SOLAR = 188
DAY_AHEAD_PRICE = 4169

SLEEP_BETWEEN_CALLS_SECONDS = 0.2

# A week this old must exist. A newer one can be late: on 2 January 2027 the
# week of 28 December was still missing.
LATE_DAYS = 60


def _berlin_midnight_ms(day: dt.date) -> int:
    """Midnight at the start of `day` in Germany, as SMARD writes it (UTC ms)."""
    return int(pd.Timestamp(day, tz=BERLIN).timestamp() * 1000)


def _fetch_file(series: int, resolution: str, start: dt.date, settings: Settings) -> list[list]:
    """One SMARD file as a list of [timestamp in ms, value] pairs."""
    name = f"{series}_DE_{resolution}_{_berlin_midnight_ms(start)}.json"
    payload = get_with_retry(f"{settings.api.smard_base}/{series}/DE/{name}", params={})
    time.sleep(SLEEP_BETWEEN_CALLS_SECONDS)
    return payload["series"]


def _fetch_days(series: int, first: dt.date, last: dt.date, settings: Settings) -> dict:
    """Hourly values for the German days first..last (inclusive).

    Downloads every week that overlaps the range, then cuts off the days
    outside it, so consecutive months join without gaps or overlaps. The
    file of a recent week may not exist yet; that isn't an error.
    """
    rows = []
    week = first - dt.timedelta(days=first.weekday())  # the Monday on or before `first`
    while week <= last:
        try:
            rows += _fetch_file(series, "hour", week, settings)
        except NotFoundError:
            if week + dt.timedelta(days=LATE_DAYS) <= dt.datetime.now(dt.UTC).date():
                raise
            print(f"  SMARD has no file for the week of {week} yet")
        week += dt.timedelta(days=7)

    start_ms = _berlin_midnight_ms(first)
    end_ms = _berlin_midnight_ms(last + dt.timedelta(days=1))
    return {"series": [row for row in rows if start_ms <= row[0] < end_ms]}


def fetch_actuals(start: dt.date, end: dt.date, settings: Settings | None = None) -> dict:
    """Actual solar generation, hourly."""
    return _fetch_days(ACTUAL_SOLAR, start, end, settings or load_settings())


def fetch_official_forecast(start: dt.date, end: dt.date, settings: Settings | None = None) -> dict:
    """Official day-ahead solar forecast by the grid operators, hourly."""
    return _fetch_days(FORECAST_SOLAR, start, end, settings or load_settings())


def fetch_prices(start: dt.date, end: dt.date, settings: Settings | None = None) -> dict:
    """Day-ahead power price for Germany and Luxembourg, hourly, in EUR/MWh.

    Only for the error analysis: tomorrow's prices are published around noon,
    after the forecast is made, so they can't be a model input.
    """
    return _fetch_days(DAY_AHEAD_PRICE, start, end, settings or load_settings())


def fetch_and_cache_capacity(settings: Settings | None = None, refresh: bool = False) -> Path:
    """Fetch installed solar capacity and cache it as a single file.

    SMARD updates this once a year: all 12 months of a year hold the same
    value. Starts one year early, because the first UTC hour of the data
    belongs to the previous year (Germany is ahead of UTC).

    `refresh` downloads it again, to pick up a new year's figure. If the
    current year isn't published yet, the previous year's figure stays in use.
    """
    settings = settings or load_settings()
    cache_path = RAW_DIR / "capacity" / "all.json"
    if refresh or not cache_path.exists():
        rows = []
        this_year = dt.datetime.now(dt.UTC).year
        for year in range(settings.start_date.year - 1, this_year + 1):
            try:
                rows += _fetch_file(CAPACITY_SOLAR, "month", dt.date(year, 1, 1), settings)
            except NotFoundError:
                if year < this_year:
                    raise
                print(f"  SMARD has no capacity for {year} yet, using {year - 1}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"series": rows}), encoding="utf-8")
    return cache_path


def _month_is_complete(payload: dict, month: dt.date) -> bool:
    """True if every hour of the German month has a value.

    SMARD can be many days late. Without this check, a month would be kept
    with its gaps and never downloaded again.
    """
    next_month = (month + dt.timedelta(days=31)).replace(day=1)
    hours = (_berlin_midnight_ms(next_month) - _berlin_midnight_ms(month)) // 3_600_000
    return sum(value is not None for _, value in payload["series"]) >= hours


def fetch_range_chunked(
    fetch_fn: Callable[[dt.date, dt.date, Settings], dict],
    kind: str,
    start_date: dt.date,
    end_date: dt.date,
    settings: Settings | None = None,
) -> list[Path]:
    """Fetch [start_date, end_date] one calendar month at a time, caching each
    (see ingest/_cache.py)."""
    settings = settings or load_settings()
    return fetch_months(
        lambda first, last: fetch_fn(first, last, settings),
        RAW_DIR / kind,
        start_date,
        end_date,
        sleep_seconds=0,  # _fetch_file already pauses after every call
        is_complete=_month_is_complete,
    )


def parse_production_series(payload: dict) -> pd.DataFrame:
    """Turn a cached payload into [timestamp_utc, value_mw]."""
    rows = payload.get("series", [])
    return pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime([row[0] for row in rows], unit="ms", utc=True),
            "value_mw": pd.Series([row[1] for row in rows], dtype="float64"),
        }
    )


# SMARD uses the same format for actuals and forecasts.
parse_forecast_series = parse_production_series


def parse_installed_capacity(payload: dict) -> pd.DataFrame:
    """Turn the cached capacity payload into [month, installed_mw].

    SMARD marks a month by its start in German time (Jan 2024 = 2023-12-31
    23:00 UTC), so convert before reading off the month.
    """
    df = parse_production_series(payload).dropna()
    berlin_start = df["timestamp_utc"].dt.tz_convert(BERLIN).dt.tz_localize(None)
    return pd.DataFrame(
        {"month": berlin_start.dt.tz_localize("UTC"), "installed_mw": df["value_mw"]}
    )
