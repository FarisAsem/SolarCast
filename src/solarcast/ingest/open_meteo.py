"""Open-Meteo client: day-ahead weather forecasts (leakage-free training
input) plus the live forecast used by the daily pipeline.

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
import json
import time
from pathlib import Path

import pandas as pd

from solarcast.config import REPO_ROOT, Location, Settings, load_settings
from solarcast.ingest._http import get_with_retry

RAW_DIR = REPO_ROOT / "data" / "raw" / "open_meteo"

# Open-Meteo's free tier is far less rate-limited than Energy-Charts
# (10,000 calls/day), but we still pause briefly and cache raw responses
# (hard rule 7).
SLEEP_BETWEEN_CALLS_SECONDS = 0.5

# Variables confirmed to actually carry data at the previous_day1 lead (see
# module docstring point 2).
HOURLY_VARIABLES = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "temperature_2m",
    "snowfall",
]


def _previous_day1_params() -> str:
    return ",".join(f"{var}_previous_day1" for var in HOURLY_VARIABLES)


def fetch_previous_runs(
    locations: tuple[Location, ...],
    start: dt.date,
    end: dt.date,
    settings: Settings | None = None,
) -> list[dict]:
    """Day-ahead (previous_day1) hourly weather for all locations, one call.

    Returns the raw JSON list from Open-Meteo: one object per location, in
    the same order as `locations`.
    """
    settings = settings or load_settings()
    params = {
        "latitude": ",".join(str(loc.lat) for loc in locations),
        "longitude": ",".join(str(loc.lon) for loc in locations),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": _previous_day1_params(),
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


def _month_starts(start_date: dt.date, end_date: dt.date) -> list[dt.date]:
    """First-of-month dates from start_date's month through end_date's month."""
    months = []
    current = start_date.replace(day=1)
    while current <= end_date:
        months.append(current)
        year, month = current.year, current.month
        current = dt.date(year + (month // 12), (month % 12) + 1, 1)
    return months


def _month_end(month_start: dt.date, overall_end: dt.date) -> dt.date:
    year, month = month_start.year, month_start.month
    next_month = dt.date(year + (month // 12), (month % 12) + 1, 1)
    return min(next_month - dt.timedelta(days=1), overall_end)


def fetch_range_chunked(
    locations: tuple[Location, ...],
    start_date: dt.date,
    end_date: dt.date,
    settings: Settings | None = None,
) -> list[Path]:
    """Fetch previous-day1 weather for all locations, one calendar month at
    a time, caching each month's response. Skips months already cached
    (hard rule 7: never refetch cached data).
    """
    settings = settings or load_settings()
    out_dir = RAW_DIR / "previous_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for month_start in _month_starts(start_date, end_date):
        month_end = _month_end(month_start, end_date)
        cache_path = out_dir / f"{month_start:%Y-%m}.json"
        paths.append(cache_path)

        if cache_path.exists():
            continue

        payload = fetch_previous_runs(locations, month_start, month_end, settings)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(SLEEP_BETWEEN_CALLS_SECONDS)

    return paths


def parse_previous_runs(payload: list[dict], locations: tuple[Location, ...]) -> pd.DataFrame:
    """Turn a fetch_previous_runs response into a tidy long DataFrame.

    Returns columns [location, timestamp_utc, <one column per weather
    variable, without the _previous_day1 suffix>]. `locations` must be the
    same tuple (same order) used to make the request, since Open-Meteo
    returns results by position, not by name.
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
            data[var] = pd.Series(hourly.get(f"{var}_previous_day1", []), dtype="float64")
        frames.append(pd.DataFrame(data))

    if not frames:
        return pd.DataFrame(columns=["location", "timestamp_utc", *HOURLY_VARIABLES])

    return pd.concat(frames, ignore_index=True)
