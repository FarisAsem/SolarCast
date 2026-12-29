"""One-off historical backfill: fetch every raw source, then build DuckDB.

Run locally (not in CI) with:

    python -m solarcast.backfill            # settings.start_date -> end of last month
    python -m solarcast.backfill --end 2025-06-30   # must be a month's last day

Only *complete* calendar months are fetched, so the training history has a
fixed, reproducible end. The current month is the daily pipeline's job;
ingest/_cache.py refreshes it on every run.

Safe to stop and re-run: final months are skipped, so a re-run only makes
the calls that are still missing.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from solarcast import storage
from solarcast.config import Settings, load_settings
from solarcast.ingest import morning_run
from solarcast.ingest import open_meteo as om
from solarcast.ingest._cache import month_starts


def last_complete_month_end(today: dt.date) -> dt.date:
    """Last day of the calendar month before `today`'s month."""
    return today.replace(day=1) - dt.timedelta(days=1)


def is_month_end(day: dt.date) -> bool:
    """True if `day` is the last day of its calendar month."""
    return (day + dt.timedelta(days=1)).day == 1


def uncached_months(cache_dir: Path, start: dt.date, end: dt.date) -> list[dt.date]:
    """Month starts in [start, end] with no final <YYYY-MM>.json in cache_dir yet."""
    return [
        month
        for month in month_starts(start, end)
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

    power = storage.power_source(settings)
    name = settings.power_source
    plan = {
        f"{name}/actuals": uncached_months(power.RAW_DIR / "actuals", start, end),
        f"{name}/official_forecast": uncached_months(
            power.RAW_DIR / "official_forecast", start, end
        ),
        f"open_meteo/{om.CACHE_FOLDER}": uncached_months(om.RAW_DIR / om.CACHE_FOLDER, start, end),
    }
    print(f"Backfill {start} -> {end}")
    for source, months in plan.items():
        print(f"  {source}: {len(months)} month(s) to fetch")

    print(f"Fetching actual generation ({name}) ...")
    power.fetch_range_chunked(power.fetch_actuals, "actuals", start, end, settings)
    print(f"Fetching official day-ahead forecast ({name}) ...")
    power.fetch_range_chunked(
        power.fetch_official_forecast, "official_forecast", start, end, settings
    )
    print(f"Fetching installed capacity ({name}) ...")
    power.fetch_and_cache_capacity(settings)
    print(f"Fetching Open-Meteo weather, forecast {om.LEAD_DAYS} days ahead ...")
    om.fetch_range_chunked(settings.locations, start, end, settings)
    days = morning_run.missing_days(end)
    print(f"Fetching ECMWF's morning runs: {len(days)} day(s) that the repo doesn't have ...")
    for day in days:
        morning_run.fetch_day(day, settings)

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
            f"--end {end} is inside the current month; only complete months are "
            f"backfilled (latest allowed: {latest_allowed})."
        )
    run_backfill(end)


if __name__ == "__main__":
    main()
