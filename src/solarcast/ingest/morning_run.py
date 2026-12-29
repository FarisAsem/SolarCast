"""Open-Meteo client: the newest weather forecast that exists at our cutoff.

ECMWF, the European weather centre, starts a new forecast at 00:00 UTC every
day. The forecast for day D uses the one started at 00:00 UTC on D-1, called
the morning run here. On 28 December 2026 Open-Meteo had it at about 05:50 UTC,
two hours before our cutoff at 08:00 UTC.

Found with live test calls to the Single Runs API:

- Its archive starts with the run of 14 March 2024.
- A run that isn't there yet is answered with status 400.
- One answer takes 5 to 30 seconds, and only one request at a time is allowed.
  Every day needs its own request, so all past runs together take hours. That
  is why they are kept in the repo (HISTORY_PATH, 1.5 MB). Only newer runs are
  downloaded, into data/raw/ like everything else.

Add the downloaded runs to the file in the repo (now and then, by hand):

    python -m solarcast.ingest.morning_run
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from solarcast.config import REPO_ROOT, Location, Settings, load_settings
from solarcast.ingest._cache import write_json
from solarcast.ingest._http import get_with_retry
from solarcast.ingest.open_meteo import HOURLY_VARIABLES, PRECEDING_HOUR_VARIABLES

RAW_DIR = REPO_ROOT / "data" / "raw" / "open_meteo" / "morning_run"
HISTORY_PATH = REPO_ROOT / "history" / "weather_morning.parquet"
MODEL = "ecmwf_ifs"
TIMEOUT_SECONDS = 90
KEYS = ["location", "hour_utc"]


class IncompleteRunError(RuntimeError):
    """The run exists, but doesn't cover the whole target day yet."""


def fetch_day(day: dt.date, settings: Settings) -> Path:
    """Download the run for target day `day`, i.e. the one of the day before.

    Raises BadRequestError if it isn't there yet and IncompleteRunError if
    values are missing. Nothing is saved then, so it can be tried again.
    """
    path = RAW_DIR / f"{day}.json"
    if path.exists():
        return path
    params = {
        "latitude": ",".join(str(loc.lat) for loc in settings.locations),
        "longitude": ",".join(str(loc.lon) for loc in settings.locations),
        "hourly": ",".join(HOURLY_VARIABLES),
        "models": MODEL,
        "run": f"{day - dt.timedelta(days=1)}T00:00",
        "forecast_days": 3,  # the third day holds the hour stamped 24:00
        "timezone": "UTC",
    }
    payload = get_with_retry(settings.api.open_meteo_single_runs_base, params, TIMEOUT_SECONDS)
    weather = parse_day(payload, day, settings.locations)
    if weather[HOURLY_VARIABLES].count().min() < 24 * len(settings.locations):
        raise IncompleteRunError(f"The run for {day} is still incomplete")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    return path


def missing_days(until: dt.date) -> list[dt.date]:
    """Target days after the history file that aren't downloaded yet, newest first."""
    first = read_history()["hour_utc"].max().date()  # its last row is stamped 24:00
    days = [first + dt.timedelta(days=i) for i in range((until - first).days + 1)]
    return [day for day in reversed(days) if not (RAW_DIR / f"{day}.json").exists()]


def parse_day(payload: list[dict], day: dt.date, locations: tuple[Location, ...]) -> pd.DataFrame:
    """One run as a long table [location, hour_utc, ...], only the hours of `day`.

    Open-Meteo stamps radiation and snowfall at the end of the hour. So the
    day's values are stamped 01:00 to 24:00 for them, and 00:00 to 23:00 for
    the others. The stamps stay as they are: features.py moves them.
    """
    start = pd.Timestamp(day, tz="UTC")
    stamps = pd.date_range(start, periods=25, freq="h", name="hour_utc")
    frames = []
    for location, result in zip(locations, payload, strict=True):
        hourly = pd.DataFrame(result["hourly"])
        hourly.index = pd.to_datetime(hourly.pop("time"), utc=True)
        hourly = hourly.reindex(stamps)[HOURLY_VARIABLES].astype("float64")
        for variable in HOURLY_VARIABLES:
            other_day = stamps[0] if variable in PRECEDING_HOUR_VARIABLES else stamps[-1]
            hourly.loc[other_day, variable] = float("nan")
        frames.append(hourly.reset_index().assign(location=location.name))
    return pd.concat(frames, ignore_index=True)[[*KEYS, *HOURLY_VARIABLES]]


def read_history() -> pd.DataFrame:
    """The past runs that are kept in the repo."""
    return pd.read_parquet(HISTORY_PATH)


def load_all(settings: Settings) -> pd.DataFrame:
    """History and downloaded runs as one table [location, hour_utc, ...]."""
    downloaded = [
        parse_day(
            json.loads(path.read_text()), dt.date.fromisoformat(path.stem), settings.locations
        )
        for path in sorted(RAW_DIR.glob("*.json"))
    ]
    # Midnight comes twice: the end of one day and the start of the next, each
    # with the values the other one lacks. first() takes the one that isn't missing.
    both = pd.concat([read_history(), *downloaded])
    return both.groupby(KEYS, as_index=False)[HOURLY_VARIABLES].first()


def main() -> None:
    """Rewrite the history file, including all downloaded runs."""
    newest = max(dt.date.fromisoformat(path.stem) for path in RAW_DIR.glob("*.json"))
    if gaps := missing_days(newest):  # missing_days() would never ask for them again
        raise SystemExit(f"Download these days first: {', '.join(map(str, gaps))}")
    table = load_all(load_settings())
    table.to_parquet(HISTORY_PATH, index=False, compression="zstd")
    print(
        f"{HISTORY_PATH.name}: {len(table):,} rows until {table['hour_utc'].max():%Y-%m-%d %H:%M}"
    )


if __name__ == "__main__":
    main()
