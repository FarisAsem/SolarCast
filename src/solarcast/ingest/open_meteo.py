"""Open-Meteo client: 48-hour-old weather forecasts, for training and for tomorrow.

They are always available in time. ingest/morning_run.py adds a newer forecast.

Why 48 hours (LEAD_DAYS = 2)? "<var>_previous_dayN" is the value predicted
N x 24 hours before the hour it is valid for. We forecast day D at 08:00 UTC
on D-1. With N = 1 the value for 14:00 on D dates from 14:00 on D-1, which
is after that cutoff. With N = 2 even the last value we need (stamped 00:00
at the end of D) dates from 00:00 on D-1, 8 hours before the cutoff.

Found with live test calls to the Previous Runs API:

- Its data starts around 20 January 2024 (see start_date in settings.yaml).
- cloud_cover_low/mid/high and snow_depth are accepted, but always null for
  past forecasts, so they aren't used.
- One call can cover several locations. The answer is then a list with one
  object per location, in the order requested.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from solarcast.config import REPO_ROOT, Location, Settings, load_settings
from solarcast.ingest._cache import fetch_months
from solarcast.ingest._http import get_with_retry

RAW_DIR = REPO_ROOT / "data" / "raw" / "open_meteo"

# Age of the training forecasts in days (see module docstring). The cache
# folder carries the number, so forecasts of different ages never mix.
LEAD_DAYS = 2
CACHE_FOLDER = f"previous_runs_day{LEAD_DAYS}"

# Be polite to a free service: a short pause between calls.
SLEEP_BETWEEN_CALLS_SECONDS = 0.5

HOURLY_VARIABLES = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "temperature_2m",
    "snowfall",
]

# Open-Meteo gives these for the hour *before* the timestamp (mean or sum).
# cloud_cover and temperature_2m are values at the timestamp itself.
PRECEDING_HOUR_VARIABLES = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "snowfall",
]


def _api_name(variable: str) -> str:
    """Name of a weather variable in the API, e.g. snowfall_previous_day2."""
    return f"{variable}_previous_day{LEAD_DAYS}"


def fetch_previous_runs(
    locations: tuple[Location, ...],
    start: dt.date,
    end: dt.date,
    settings: Settings | None = None,
) -> list[dict]:
    """Hourly weather as forecast LEAD_DAYS earlier, all locations, one call.

    Returns the raw JSON list from Open-Meteo: one object per location, in
    the same order as `locations`.
    """
    settings = settings or load_settings()
    params = {
        "latitude": ",".join(str(loc.lat) for loc in locations),
        "longitude": ",".join(str(loc.lon) for loc in locations),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(_api_name(var) for var in HOURLY_VARIABLES),
        "timezone": "UTC",
    }
    return get_with_retry(settings.api.open_meteo_previous_runs_base, params)


def fetch_range_chunked(
    locations: tuple[Location, ...],
    start_date: dt.date,
    end_date: dt.date,
    settings: Settings | None = None,
) -> list[Path]:
    """Fetch the training weather for all locations, one calendar month at
    a time. Complete months are fetched once and never again; a
    month that is still incomplete is refreshed on every run (see
    ingest/_cache.py).
    """
    settings = settings or load_settings()
    return fetch_months(
        lambda first, last: fetch_previous_runs(locations, first, last, settings),
        RAW_DIR / CACHE_FOLDER,
        start_date,
        end_date,
        SLEEP_BETWEEN_CALLS_SECONDS,
    )


def parse_previous_runs(payload: list[dict], locations: tuple[Location, ...]) -> pd.DataFrame:
    """Turn a fetch_previous_runs response into a tidy long DataFrame.

    Returns columns [location, timestamp_utc, <one column per weather
    variable, without the _previous_dayN suffix>]. `locations` must be the
    same tuple (same order) used to make the request, since Open-Meteo
    returns results by position, not by name. Raises KeyError if the
    payload holds forecasts of another age than LEAD_DAYS.
    """
    frames = []
    for location, result in zip(locations, payload):
        hourly = result.get("hourly", {})
        data = {
            "location": location.name,
            "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
        }
        for var in HOURLY_VARIABLES:
            # float64 so an all-null column (e.g. before the API's window
            # starts) is NaN, not object dtype.
            data[var] = pd.Series(hourly[_api_name(var)], dtype="float64")
        frames.append(pd.DataFrame(data))

    if not frames:
        return pd.DataFrame(columns=["location", "timestamp_utc", *HOURLY_VARIABLES])

    return pd.concat(frames, ignore_index=True)
