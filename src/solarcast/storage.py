"""Raw cached JSON -> clean, UTC-hourly DuckDB tables.

Reads whatever is already cached under data/raw/ (see the ingest/ modules --
this module does no fetching itself), cleans it,
aggregates sub-hourly series to hourly means, runs data-quality checks, and
writes five tables to data/processed/solarcast.duckdb:

- actuals(hour_utc, solar_mw)              -- national, from settings.power_source
- official_forecast(hour_utc, solar_mw)    -- national, from settings.power_source
- capacity(month, installed_mw)            -- national installed PV, monthly
- weather_da(location, hour_utc, ...)      -- per-location weather, forecast 48 hours ahead
- weather_morning(location, hour_utc, ...) -- the same from the newest run before our cutoff

Everything is stored in UTC; convert to Europe/Berlin only for
display.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import duckdb
import pandas as pd

from solarcast.config import REPO_ROOT, Settings, load_settings
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import morning_run, smard
from solarcast.ingest import open_meteo as om

DB_PATH = REPO_ROOT / "data" / "processed" / "solarcast.duckdb"
BACKTEST_PATH = DB_PATH.with_name("backtest.parquet")  # hourly, written by models/blend.py

# Only used to *find* DST-switch days for the spot check -- storage stays UTC.
BERLIN = "Europe/Berlin"


def connect(db_path: Path = DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the DuckDB file with its session TimeZone forced to UTC.

    DuckDB otherwise defaults a connection's TimeZone to whatever the OS is
    set to -- values are still stored
    correctly as UTC instants, but SELECT would *display* them shifted,
    which defeats the point of storing UTC. Every reader of this DB
    (pipeline, notebooks, the dashboard) should use this instead of calling
    duckdb.connect() directly.
    """
    con = duckdb.connect(str(db_path), read_only=read_only)
    con.execute("SET TimeZone='UTC'")
    return con


@dataclass
class QualityReport:
    """Summary of cleaning decisions for one table -- printed, not hidden."""

    table: str
    row_count: int
    duplicate_timestamps: int = 0
    missing_hours: int = 0
    null_hours: int = 0
    incomplete_days: int = 0
    negative_values_clipped: int = 0
    notes: list[str] = field(default_factory=list)

    def is_clean(self) -> bool:
        return (
            self.duplicate_timestamps == 0
            and self.missing_hours == 0
            and self.null_hours == 0
            and self.incomplete_days == 0
            and self.negative_values_clipped == 0
        )

    def __str__(self) -> str:
        status = "clean" if self.is_clean() else "issues found"
        lines = [
            f"[{self.table}] {self.row_count} rows ({status})",
            f"  duplicate timestamps dropped: {self.duplicate_timestamps}",
            f"  missing hours (vs. full grid): {self.missing_hours}",
            f"  hours with null values:        {self.null_hours}",
            f"  interior days != 24 rows:      {self.incomplete_days}",
            f"  negative values clipped to 0:  {self.negative_values_clipped}",
        ]
        lines += [f"  note: {note}" for note in self.notes]
        return "\n".join(lines)


def power_source(settings: Settings) -> ModuleType:
    """The ingest module that settings.power_source names (same functions in both)."""
    sources = {"smard": smard, "energy_charts": ec}
    if settings.power_source not in sources:
        raise ValueError(f"power_source must be one of {sorted(sources)}")
    return sources[settings.power_source]


def _iter_cached_json(dir_path: Path) -> list[dict]:
    if not dir_path.exists():
        return []
    return [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(dir_path.glob("*.json"))
    ]


def _dedupe(df: pd.DataFrame, key_cols: list[str]) -> tuple[pd.DataFrame, int]:
    n_before = len(df)
    deduped = df.drop_duplicates(subset=key_cols, keep="first")
    return deduped, n_before - len(deduped)


def _resample_hourly_mean(df: pd.DataFrame, timestamp_col: str, value_col: str) -> pd.DataFrame:
    """Aggregate a sub-hourly (15-min for Energy-Charts) MW series to hourly means."""
    series = df.set_index(timestamp_col)[value_col].sort_index()
    hourly = series.resample("1h").mean()
    return hourly.reset_index().rename(columns={timestamp_col: "hour_utc"})


def _clip_negative(df: pd.DataFrame, value_col: str) -> tuple[pd.DataFrame, int]:
    """Generation can't be physically negative; clip and report, don't drop
    (dropping would leave a hole in the hourly grid)."""
    negative_mask = df[value_col] < 0
    n_negative = int(negative_mask.sum())
    if n_negative:
        df = df.copy()
        df.loc[negative_mask, value_col] = 0.0
    return df, n_negative


def _count_missing_hours(df: pd.DataFrame, ts_col: str, group_cols: list[str] | None = None) -> int:
    """Missing hourly timestamps vs. the full expected grid for the data's
    own min/max range (per group, e.g. per location, if group_cols given).

    Note: after _resample_hourly_mean the grid is always complete (gaps
    become NaN rows), so for resampled series use _count_null_hours too.
    """
    if df.empty:
        return 0
    if group_cols:
        return sum(_count_missing_hours(group, ts_col) for _, group in df.groupby(group_cols))
    full_grid = pd.date_range(df[ts_col].min(), df[ts_col].max(), freq="1h", tz="UTC")
    return len(full_grid) - df[ts_col].nunique()


def _count_null_hours(df: pd.DataFrame, value_cols: list[str]) -> int:
    """Rows where any value column is NaN -- a gap in the source data
    (resampling an hour with no 15-min readings, or a null in the JSON)."""
    if df.empty:
        return 0
    return int(df[value_cols].isna().any(axis=1).sum())


def _incomplete_days(
    df: pd.DataFrame, ts_col: str, group_cols: list[str] | None = None
) -> list[str]:
    """Interior UTC days whose row count isn't exactly 24.

    The first and last day of each series are skipped: they're partial by
    construction (Energy-Charts serves Europe/Berlin days, so a backfill
    starts at 23:00 or 22:00 UTC; "today" is still in progress). Every UTC
    day has 24 hours -- DST doesn't exist in UTC -- so any interior day that
    isn't 24 means the source dropped or doubled rows.
    """
    if df.empty:
        return []
    if group_cols:
        flagged: list[str] = []
        for key, group in df.groupby(group_cols):
            label = key[0] if isinstance(key, tuple) else key
            flagged += [f"{label}:{day}" for day in _incomplete_days(group, ts_col)]
        return flagged
    per_day = df.groupby(df[ts_col].dt.date).size()
    interior = per_day.iloc[1:-1]
    return [str(day) for day, count in interior.items() if count != 24]


def _dst_transition_dates(start: pd.Timestamp, end: pd.Timestamp) -> list[dt.date]:
    """Dates in [start, end] on which Europe/Berlin switches DST.

    Found by checking where the Berlin UTC offset differs from the day
    before, rather than hardcoding "last Sunday of March/October".
    """
    days = pd.date_range(start.normalize(), end.normalize(), freq="1D", tz="UTC")
    if len(days) < 2:
        return []
    offsets = (days + pd.Timedelta(hours=12)).tz_convert(BERLIN).map(lambda t: t.utcoffset())
    return [
        day.date() for day, prev, cur in zip(days[1:], offsets[:-1], offsets[1:]) if prev != cur
    ]


def _dst_spot_check(df: pd.DataFrame, ts_col: str, value_cols: list[str]) -> list[str]:
    """One note per DST-switch day in range: row count and nulls that UTC day.

    Storing UTC means DST days should look like any other day (24 rows, no
    nulls). If the raw source mishandled the local-time switch, it shows up
    here first, so these days get an explicit line in the report.
    """
    if df.empty:
        return []
    notes = []
    dates = df[ts_col].dt.date
    for day in _dst_transition_dates(df[ts_col].min(), df[ts_col].max()):
        rows = df[dates == day]
        n_null = _count_null_hours(rows, value_cols)
        status = "ok" if len(rows) == 24 and n_null == 0 else "CHECK"
        notes.append(f"DST day {day}: {len(rows)} rows, {n_null} null -> {status}")
    return notes


def _hourly_report(table: str, hourly: pd.DataFrame, n_dupe: int, n_neg: int) -> QualityReport:
    """Quality report for a national hourly [hour_utc, solar_mw] series."""
    return QualityReport(
        table=table,
        row_count=len(hourly),
        duplicate_timestamps=n_dupe,
        missing_hours=_count_missing_hours(hourly, "hour_utc"),
        null_hours=_count_null_hours(hourly, ["solar_mw"]),
        incomplete_days=len(_incomplete_days(hourly, "hour_utc")),
        negative_values_clipped=n_neg,
        notes=_dst_spot_check(hourly, "hour_utc", ["solar_mw"]),
    )


def load_actuals(settings: Settings | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Cached actual generation -> hourly [hour_utc, solar_mw]."""
    source = power_source(settings or load_settings())
    payloads = _iter_cached_json(source.RAW_DIR / "actuals")
    frames = [source.parse_production_series(p) for p in payloads]
    raw = pd.concat(frames, ignore_index=True) if frames else source.parse_production_series({})

    raw, n_dupe = _dedupe(raw, ["timestamp_utc"])
    hourly = _resample_hourly_mean(raw, "timestamp_utc", "value_mw").rename(
        columns={"value_mw": "solar_mw"}
    )
    hourly, n_neg = _clip_negative(hourly, "solar_mw")
    return hourly, _hourly_report("actuals", hourly, n_dupe, n_neg)


def load_official_forecast(settings: Settings | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Cached official day-ahead forecast -> hourly [hour_utc, solar_mw]."""
    source = power_source(settings or load_settings())
    payloads = _iter_cached_json(source.RAW_DIR / "official_forecast")
    frames = [source.parse_forecast_series(p) for p in payloads]
    raw = pd.concat(frames, ignore_index=True) if frames else source.parse_forecast_series({})

    raw, n_dupe = _dedupe(raw, ["timestamp_utc"])
    hourly = _resample_hourly_mean(raw, "timestamp_utc", "value_mw").rename(
        columns={"value_mw": "solar_mw"}
    )
    hourly, n_neg = _clip_negative(hourly, "solar_mw")
    return hourly, _hourly_report("official_forecast", hourly, n_dupe, n_neg)


def load_capacity(settings: Settings | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Cached installed capacity -> monthly [month, installed_mw].

    Already monthly (no sub-hourly resampling needed); "missing hours" isn't
    meaningful here, so that check is skipped and noted.
    """
    source = power_source(settings or load_settings())
    payloads = _iter_cached_json(source.RAW_DIR / "capacity")
    frames = [source.parse_installed_capacity(p) for p in payloads]
    raw = pd.concat(frames, ignore_index=True) if frames else source.parse_installed_capacity({})

    monthly, n_dupe = _dedupe(raw, ["month"])
    monthly = monthly.sort_values("month").reset_index(drop=True)
    monthly, n_neg = _clip_negative(monthly, "installed_mw")

    report = QualityReport(
        table="capacity",
        row_count=len(monthly),
        duplicate_timestamps=n_dupe,
        negative_values_clipped=n_neg,
        notes=["monthly series -- missing-hours check not applicable"],
    )
    return monthly, report


def load_weather_da(settings: Settings | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Cached weather forecast responses -> hourly [location, hour_utc, ...].

    Already hourly at source (Open-Meteo), so no resampling -- just dedupe,
    sort, and quality-check per location.
    """
    settings = settings or load_settings()
    payloads = _iter_cached_json(om.RAW_DIR / om.CACHE_FOLDER)
    frames = [om.parse_previous_runs(payload, settings.locations) for payload in payloads]
    raw = (
        pd.concat(frames, ignore_index=True)
        if frames
        else om.parse_previous_runs([], settings.locations)
    )

    raw, n_dupe = _dedupe(raw, ["location", "timestamp_utc"])
    raw = raw.sort_values(["location", "timestamp_utc"]).reset_index(drop=True)
    raw = raw.rename(columns={"timestamp_utc": "hour_utc"})
    return raw, _weather_report("weather_da", raw, n_dupe)


def load_weather_morning(settings: Settings | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Weather from ECMWF's morning runs -> hourly [location, hour_utc, ...]."""
    raw = morning_run.load_all(settings or load_settings())
    return raw, _weather_report("weather_morning", raw, n_dupe=0)


def _weather_report(table: str, raw: pd.DataFrame, n_dupe: int) -> QualityReport:
    """Quality report for a per-location hourly weather table."""
    value_cols = om.HOURLY_VARIABLES
    # DST check on one location is enough: all 10 come from the same call.
    first_location = raw[raw["location"] == raw["location"].iloc[0]] if not raw.empty else raw

    return QualityReport(
        table=table,
        row_count=len(raw),
        duplicate_timestamps=n_dupe,
        missing_hours=_count_missing_hours(raw, "hour_utc", group_cols=["location"]),
        null_hours=_count_null_hours(raw, value_cols),
        incomplete_days=len(_incomplete_days(raw, "hour_utc", group_cols=["location"])),
        notes=_dst_spot_check(first_location, "hour_utc", value_cols),
    )


def _write_table(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> None:
    con.register("_tmp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")


def build_database(
    settings: Settings | None = None, db_path: Path = DB_PATH
) -> dict[str, QualityReport]:
    """Load every cached raw source, clean it, and (re)write DuckDB tables.

    Safe to re-run: each table is fully replaced from the current contents
    of data/raw/, so re-running after more months are cached just refreshes
    the tables. Returns one QualityReport per table so callers (and the
    daily pipeline) can decide whether to alert on data issues.
    """
    settings = settings or load_settings()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    reports: dict[str, QualityReport] = {}
    con = connect(db_path)
    try:
        for table, loader in [
            ("actuals", load_actuals),
            ("official_forecast", load_official_forecast),
            ("capacity", load_capacity),
            ("weather_da", load_weather_da),
            ("weather_morning", load_weather_morning),
        ]:
            df, report = loader(settings)
            _write_table(con, table, df)
            reports[table] = report
    finally:
        con.close()

    return reports
