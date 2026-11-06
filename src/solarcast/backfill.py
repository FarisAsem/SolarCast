"""One-off historical backfill: fetch every raw source, then build DuckDB.

Run locally (not in CI) with:

    python -m solarcast.backfill            # settings.start_date -> end of last month
    python -m solarcast.backfill --end 2025-06-30   # must be a month's last day

Only *complete* calendar months are fetched. fetch_range_chunked caches one
file per month and never refetches it (hard rule 7), so caching a month
that is still in progress would freeze it at whatever day it was fetched
on. Keeping the current month for the daily pipeline (Phase 5) avoids that.

Safe to stop and re-run: already-cached months are skipped, so a re-run
only makes the calls that are still missing.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from solarcast import storage
from solarcast.config import Settings, load_settings
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import open_meteo as om


def last_complete_month_end(today: dt.date) -> dt.date:
    """Last day of the calendar month before `today`'s month."""
    return today.replace(day=1) - dt.timedelta(days=1)


def is_month_end(day: dt.date) -> bool:
    """True if `day` is the last day of its calendar month."""
    return (day + dt.timedelta(days=1)).day == 1


def uncached_months(cache_dir: Path, start: dt.date, end: dt.date) -> list[dt.date]:
    """Month starts in [start, end] with no <YYYY-MM>.json in cache_dir yet."""
    return [
        month
        for month in ec._month_starts(start, end)
        if not (cache_dir / f"{month:%Y-%m}.json").exists()
    ]


def run_backfill(
    end: dt.date, settings: Settings | None = None
) -> dict[str, storage.QualityReport]:
    """Fetch all sources from settings.start_date to `end`, then build DuckDB."""
    settings = settings or load_settings()
    start = settings.start_date

    if not is_month_end(end):
        raise ValueError(f"end={end} must be the last day of a month (see module docstring)")

    plan = {
        "energy_charts/actuals": uncached_months(ec.RAW_DIR / "actuals", start, end),
        "energy_charts/official_forecast": uncached_months(
            ec.RAW_DIR / "official_forecast", start, end
        ),
        "open_meteo/previous_runs": uncached_months(om.RAW_DIR / "previous_runs", start, end),
    }
    print(f"Backfill {start} -> {end}")
    for source, months in plan.items():
        print(f"  {source}: {len(months)} month(s) to fetch")

    print("Fetching Energy-Charts actuals ...")
    ec.fetch_range_chunked(ec.fetch_actuals, "actuals", start, end, settings)
    print("Fetching Energy-Charts official day-ahead forecast ...")
    ec.fetch_range_chunked(ec.fetch_official_forecast, "official_forecast", start, end, settings)
    print("Fetching Energy-Charts installed capacity ...")
    ec.fetch_and_cache_capacity(settings)
    print("Fetching Open-Meteo day-ahead weather ...")
    om.fetch_range_chunked(settings.locations, start, end, settings)

    print("Building DuckDB ...")
    reports = storage.build_database(settings)
    for report in reports.values():
        print(report)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--end",
        type=dt.date.fromisoformat,
        default=None,
        help="Last day to fetch (YYYY-MM-DD, must be a month's last day). "
        "Default: end of last complete month.",
    )
    args = parser.parse_args()

    latest_allowed = last_complete_month_end(dt.datetime.now(dt.UTC).date())
    end = args.end or latest_allowed
    if not is_month_end(end):
        parser.error(f"--end {end} must be the last day of a month.")
    if end > latest_allowed:
        parser.error(
            f"--end {end} is inside the current month; only complete months can be "
            f"cached (latest allowed: {latest_allowed})."
        )
    run_backfill(end)


if __name__ == "__main__":
    main()
