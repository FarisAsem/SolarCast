"""Open-Meteo client: 48-hour-old weather forecasts (leakage-free training
input) plus the live forecast used by the daily pipeline.

Why 48 hours (LEAD_DAYS = 2)? "<var>_previous_dayN" is the value predicted
N x 24 hours before the hour it is valid for. We forecast day D at 08:00 UTC
on D-1. With N = 1 the value for 14:00 on D dates from 14:00 on D-1, which
is after that cutoff. With N = 2 even the last value we need (stamped 00:00
at the end of D) dates from 00:00 on D-1, 8 hours before the cutoff.

Two things below were verified with live test calls rather than guessed
(hard rule 8), because the Previous Runs API's docs page is a
JS-driven request builder, not a static parameter table:

1. The Previous Runs API (previous-runs-api.open-meteo.com) is a
   **rolling-window** endpoint, not a full archive back to Jan 2024 as
   PROJECT_PLAN.md assumed. Its "<var>_previous_day1" series only has data
   from ~2024-01-20 onward (confirmed 2026-09-11) -- config/settings.yaml's
   start_date was updated to match.
2. cloud_cover_low/mid/high and snow_depth are accepted as params but are
   *always null* at the previous_day1 lead (confirmed across a 10-day
   sample) -- likely not part of the archived model output for that lead
   time. They're excluded from HOURLY_VARIABLES below rather than kept as
   dead columns. cloud_cover (total) and snowfall do have real data.

Multiple locations can be requested in one call via comma-separated
latitude/longitude; the response is then a JSON list, one object per
location, in the same order as requested (confirmed live). We use this to
fetch all 10 locations per month in a single call.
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

# Open-Meteo's free tier is far less rate-limited than Energy-Charts
# (10,000 calls/day), but we still pause briefly and cache raw responses
# (hard rule 7).
SLEEP_BETWEEN_CALLS_SECONDS = 0.5

# Variables confirmed to carry data at the previous_day1 lead (see module
# docstring point 2). For LEAD_DAYS = 2, check null_hours after the backfill.
HOURLY_VARIABLES = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "temperature_2m",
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


def fetch_live_forecast(
    locations: tuple[Location, ...], settings: Settings | None = None
) -> list[dict]:
    """Today's live forecast for all locations (used by the daily pipeline
    from Phase 5 onward to get tomorrow's weather). No _previous_dayN
    suffix here -- this *is* the current forecast run.
    """
    settings = settings or load_settings()
    params = {
        "latitude": ",".join(str(loc.lat) for loc in locations),
        "longitude": ",".join(str(loc.lon) for loc in locations),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
    }
    return get_with_retry(settings.api.open_meteo_forecast_base, params)


def fetch_range_chunked(
    locations: tuple[Location, ...],
    start_date: dt.date,
    end_date: dt.date,
    settings: Settings | None = None,
) -> list[Path]:
    """Fetch the training weather for all locations, one calendar month at
    a time. Complete months are fetched once and never again (hard rule 7); a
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
