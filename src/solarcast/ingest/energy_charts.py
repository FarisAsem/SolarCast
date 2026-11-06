"""Energy-Charts API client: actuals, official day-ahead forecast, capacity.

Endpoints and parameters below were verified against the live schema at
https://api.energy-charts.info/openapi.json (hard rule 8: never
guess API parameters).

Energy-Charts has strict rate limits, so every fetch here:
- is cached to disk (data/raw/energy_charts/<kind>/<YYYY-MM>.json) and never
  re-requested once cached,
- is chunked month-by-month via fetch_range_chunked,
- retries with backoff and sleeps briefly between calls.

Fetching (I/O, caching, retries) is kept separate from parsing (pure
functions turning a JSON payload into a DataFrame) so the parsing logic can
be unit-tested with saved sample responses and no network access.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from solarcast.config import REPO_ROOT, Settings, load_settings
from solarcast.ingest._http import get_with_retry

RAW_DIR = REPO_ROOT / "data" / "raw" / "energy_charts"

# Be polite to a rate-limited API: short pause between successive calls,
# on top of the retry backoff for failures (see ingest/_http.py).
SLEEP_BETWEEN_CALLS_SECONDS = 1.5


def fetch_actuals(start: dt.date, end: dt.date, settings: Settings | None = None) -> dict:
    """Actual public net solar generation, /public_power.

    Note (verified from the captured fixture, start=end=2024-06-01): the API
    reads `start`/`end` as *inclusive Europe/Berlin calendar days*, so the
    response spans 2024-05-31 22:00Z -> 2024-06-01 21:45Z. Consecutive monthly
    chunks therefore tile without gaps or overlap; only the very first and
    last UTC day of a backfill are partial. Same for /public_power_forecast.
    """
    settings = settings or load_settings()
    url = f"{settings.api.energy_charts_base}/public_power"
    params = {"country": settings.country, "start": start.isoformat(), "end": end.isoformat()}
    return get_with_retry(url, params)


def fetch_official_forecast(start: dt.date, end: dt.date, settings: Settings | None = None) -> dict:
    """Official day-ahead solar forecast, /public_power_forecast."""
    settings = settings or load_settings()
    url = f"{settings.api.energy_charts_base}/public_power_forecast"
    params = {
        "country": settings.country,
        "production_type": "solar",
        "forecast_type": "day-ahead",
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    return get_with_retry(url, params)


def fetch_installed_capacity(settings: Settings | None = None) -> dict:
    """Monthly installed PV capacity, /installed_power.

    Unlike /public_power and /public_power_forecast, this endpoint takes no
    date range -- it always returns the *entire* history for the given
    time_step. So it deliberately does NOT go through fetch_range_chunked
    (that would mean ~30 near-identical monthly calls, one rate-limited
    request each, all returning the same growing series). Use
    fetch_and_cache_capacity below instead, which caches it as one file.
    """
    settings = settings or load_settings()
    url = f"{settings.api.energy_charts_base}/installed_power"
    params = {"country": settings.country, "time_step": "monthly"}
    return get_with_retry(url, params)


def fetch_and_cache_capacity(settings: Settings | None = None) -> Path:
    """Fetch /installed_power once and cache it as a single file.

    Re-running just reuses the cache (hard rule 7). To refresh (capacity
    changes slowly -- monthly at most), delete the cache file manually.
    """
    out_dir = RAW_DIR / "capacity"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "all.json"

    if not cache_path.exists():
        payload = fetch_installed_capacity(settings)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    return cache_path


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
    fetch_fn: Callable[[dt.date, dt.date, Settings], dict],
    kind: str,
    start_date: dt.date,
    end_date: dt.date,
    settings: Settings | None = None,
) -> list[Path]:
    """Fetch [start_date, end_date] one calendar month at a time, caching each.

    Skips months whose cache file already exists on disk (hard rule 7: never
    refetch cached data). Returns the list of cache file paths for the range
    (whether freshly fetched or already cached).
    """
    settings = settings or load_settings()
    out_dir = RAW_DIR / kind
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for month_start in _month_starts(start_date, end_date):
        month_end = _month_end(month_start, end_date)
        cache_path = out_dir / f"{month_start:%Y-%m}.json"
        paths.append(cache_path)

        if cache_path.exists():
            continue

        payload = fetch_fn(month_start, month_end, settings)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(SLEEP_BETWEEN_CALLS_SECONDS)

    return paths


def parse_production_series(payload: dict, production_type: str = "Solar") -> pd.DataFrame:
    """Turn a /public_power payload into a tidy frame.

    Returns columns [timestamp_utc, value_mw], one row per timestamp in the
    payload (native resolution -- 15-minute for Energy-Charts -- left as-is;
    hourly aggregation happens in storage.py).
    """
    timestamps = payload.get("unix_seconds", [])
    series = next(
        (p for p in payload.get("production_types", []) if p.get("name") == production_type),
        None,
    )
    if series is None:
        return pd.DataFrame(columns=["timestamp_utc", "value_mw"])

    return pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(timestamps, unit="s", utc=True),
            # float64 even if every value is null (JSON null -> NaN), so
            # downstream resampling never sees an object-dtype column.
            "value_mw": pd.Series(series["data"], dtype="float64"),
        }
    )


def parse_forecast_series(payload: dict) -> pd.DataFrame:
    """Turn a /public_power_forecast payload into [timestamp_utc, value_mw].

    Verified against a live call (2026-09-11), not guessed: unlike
    /public_power, this endpoint has a *different* response shape -- since
    the query already pins one production_type/forecast_type, it returns a
    flat "forecast_values" array (paired with "unix_seconds") instead of a
    "production_types" list.
    """
    timestamps = payload.get("unix_seconds", [])
    values = payload.get("forecast_values", [])
    return pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(timestamps, unit="s", utc=True),
            "value_mw": pd.Series(values, dtype="float64"),
        }
    )


def parse_installed_capacity(payload: dict, production_type: str = "Solar DC") -> pd.DataFrame:
    """Turn an /installed_power payload into [month, installed_mw].

    Verified against a live call (2026-09-11), not guessed:
    - "time" is a list of "MM.YYYY" strings, not unix_seconds like the power
      endpoints.
    - There's no plain "Solar" series -- it's split into "Solar DC" (module/
      nameplate capacity, the usual meaning of "installed PV capacity") and
      "Solar AC" (inverter-limited). We use DC by default.
    - Values are in **GW**, not MW (unlike /public_power and
      /public_power_forecast) -- converted to MW here so every table in
      DuckDB uses the same unit.
    """
    timestamps = payload.get("time", [])
    series = next(
        (p for p in payload.get("production_types", []) if p.get("name") == production_type),
        None,
    )
    if series is None:
        return pd.DataFrame(columns=["month", "installed_mw"])

    months = pd.to_datetime(timestamps, format="%m.%Y", utc=True)
    installed_mw = [value * 1000 for value in series["data"]]

    return pd.DataFrame({"month": months, "installed_mw": installed_mw})
