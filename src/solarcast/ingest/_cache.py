"""Shared month-by-month raw cache for the ingest modules.

One JSON file per calendar month, in one of two states:

- ``2026-10.json``         -- final: the whole month, never refetched
- ``2026-11.partial.json`` -- month still incomplete: refetched on every run

Without the second state, a month fetched while still running would be
treated as cached and stay cut off at the day it was first fetched.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# A month only becomes final this many days after it ends, so hours that are
# published late aren't frozen as nulls. A cautious guess, not an API guarantee;
# the only cost of a larger value is a few extra refetches early in a month.
SETTLE_DAYS = 3


def month_starts(start_date: dt.date, end_date: dt.date) -> list[dt.date]:
    """First-of-month dates from start_date's month through end_date's month."""
    months = []
    current = start_date.replace(day=1)
    while current <= end_date:
        months.append(current)
        current = _next_month(current)
    return months


def _next_month(month_start: dt.date) -> dt.date:
    year, month = month_start.year, month_start.month
    return dt.date(year + (month // 12), (month % 12) + 1, 1)


def write_json(path: Path, payload: Any) -> None:
    """Write via a temp file, so an interrupted run can't leave a broken cache file."""
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(path)


def fetch_months(
    fetch_month: Callable[[dt.date, dt.date], Any],
    cache_dir: Path,
    start_date: dt.date,
    end_date: dt.date,
    sleep_seconds: float,
    today: dt.date | None = None,
    is_complete: Callable[[Any, dt.date], bool] = lambda payload, month: True,
) -> list[Path]:
    """Call fetch_month(first_day, last_day) for each month that isn't final yet.

    Returns one cache path per month in the range, final or partial. `today`
    (UTC) defaults to the current date; tests pass it in. A month for which
    is_complete(payload, first day) says no stays partial, however old it is.
    """
    today = today or dt.datetime.now(dt.UTC).date()
    cache_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for month_start in month_starts(start_date, end_date):
        final_path = cache_dir / f"{month_start:%Y-%m}.json"
        partial_path = cache_dir / f"{month_start:%Y-%m}.partial.json"

        if final_path.exists():
            paths.append(final_path)
            continue

        month_end = _next_month(month_start) - dt.timedelta(days=1)
        # Final = we ask for the whole month AND it ended long enough ago.
        is_final = end_date >= month_end and today > month_end + dt.timedelta(days=SETTLE_DAYS)

        payload = fetch_month(month_start, min(month_end, end_date))
        is_final = is_final and is_complete(payload, month_start)
        path = final_path if is_final else partial_path
        write_json(path, payload)
        if is_final:
            partial_path.unlink(missing_ok=True)
        paths.append(path)
        print(f"  saved {path.name}", flush=True)  # a full load takes minutes
        time.sleep(sleep_seconds)

    return paths
