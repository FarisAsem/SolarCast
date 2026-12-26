"""Daily job: load new data, forecast tomorrow, score past forecasts.

    python -m solarcast.pipeline

Meant to run at about 08:00 UTC. Safe to run again: a day that already has a
forecast keeps it. Writes three small files, which the dashboard reads:

- published/forecasts.csv -- one row per forecast hour. Rows are only ever
  added, never changed, so the file shows what was really predicted.
  solarcast_mw is the forecast, lgbm_mw and lstm_mw are the two models in it.
- published/results.csv   -- every past forecast hour next to the actual
  generation, the baselines and the official forecast.
- published/metrics.csv   -- error per day and forecast.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd

from solarcast import storage
from solarcast.baselines import LAST_FULL_DAY_LAG_DAYS, build_baseline_frame
from solarcast.config import REPO_ROOT, Settings, load_settings
from solarcast.evaluate import BASELINES, capacity_for_hours, daylight_mask, mae, nmae
from solarcast.features import TARGET, WEATHER_VARIABLES, load_features
from solarcast.ingest import open_meteo as om
from solarcast.models import blend

PUBLISHED_DIR = REPO_ROOT / "published"
CUTOFF = dt.time(8, 0)  # UTC, on the day before the target day
FORECASTS = [*BASELINES, "solarcast_mw"]


def fetch_latest(today: dt.date, settings: Settings) -> None:
    """Download what is new. Finished months come from the cache."""
    power, start = storage.power_source(settings), settings.start_date
    print("Fetching generation, official forecast and capacity ...")
    power.fetch_range_chunked(power.fetch_actuals, "actuals", start, today, settings)
    power.fetch_range_chunked(
        power.fetch_official_forecast, "official_forecast", start, today, settings
    )
    power.fetch_and_cache_capacity(settings, refresh=True)
    # Two days ahead: the radiation of tomorrow's last hour is stamped 00:00
    # on the day after.
    print("Fetching weather forecasts ...")
    om.fetch_range_chunked(settings.locations, start, today + dt.timedelta(days=2), settings)


def make_forecast(con: duckdb.DuckDBPyConnection, now: pd.Timestamp) -> pd.DataFrame:
    """Forecast tomorrow, using generation up to two days before it.

    Does the same as the backtest: the models are trained on everything before
    tomorrow's month, and the level correction learns from the forecasts since
    the month before. Training takes a minute or two, so no model is saved.
    """
    today = now.floor("D")
    tomorrow = today + pd.Timedelta(days=1)
    hours = pd.date_range(tomorrow, periods=24, freq="h", name="hour_utc")

    data = load_features(con).dropna(subset=WEATHER_VARIABLES)
    if not hours.isin(data.index).all():
        raise SystemExit(f"No complete weather forecast for {tomorrow:%Y-%m-%d} yet. Try later.")
    data = data[data.index <= hours[-1]]
    data.loc[data.index >= today, TARGET] = float("nan")  # today isn't over yet

    actuals_until = data[TARGET].last_valid_index()
    last_full_day = tomorrow - pd.Timedelta(days=LAST_FULL_DAY_LAG_DAYS)
    # The hours after 20:00 UTC are dark, so they may be missing.
    if actuals_until < last_full_day + pd.Timedelta(hours=20):
        print(f"WARNING: generation for {last_full_day:%Y-%m-%d} is incomplete")

    month = tomorrow.tz_localize(None).to_period("M")
    forecast = blend.forecast_months(data, [month - 1, month]).reindex(hours)
    forecast[~daylight_mask(hours, load_settings().locations)] = 0.0
    capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    capacity_mw = capacity_for_hours(capacity, hours)

    return pd.DataFrame(
        {
            "made_at": now.floor("s"),
            "late": now > today + pd.Timedelta(hours=CUTOFF.hour),
            "actuals_until": actuals_until,
            "capacity_mw": capacity_mw,
        },
        index=hours,
    ).join(forecast.mul(capacity_mw, axis=0).add_suffix("_mw").round(1))


def read_forecasts(path: Path) -> pd.DataFrame:
    """published/forecasts.csv, indexed by hour_utc."""
    frame = pd.read_csv(path, parse_dates=["hour_utc", "made_at", "actuals_until"])
    return frame.set_index("hour_utc")


def add_forecast(forecast: pd.DataFrame, path: Path) -> bool:
    """Append a day's forecast. Returns False if that day already has one."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(path, lineterminator="\n")
        return True
    saved = read_forecasts(path)
    if forecast.index.isin(saved.index).any():
        return False
    # Same column order as in the file, since the rows are added without a header.
    forecast[saved.columns].to_csv(path, mode="a", header=False, lineterminator="\n")
    return True


def score(
    con: duckdb.DuckDBPyConnection, forecasts: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare past forecasts with what happened: (hourly results, daily metrics).

    A day is scored once all of its daylight hours have a value for the
    actuals and for every forecast.
    """
    results = build_baseline_frame(con).join(
        forecasts[["solarcast_mw", "capacity_mw"]], how="inner"
    )
    daylight_hours = forecasts.index[daylight_mask(forecasts.index, settings.locations)]

    rows = []
    for day, hours in daylight_hours.groupby(daylight_hours.date).items():
        scored = results.reindex(hours)
        if scored.isna().any(axis=None):
            continue
        for name in FORECASTS:
            rows.append(
                {
                    "day": day,
                    "forecast": name.removesuffix("_mw"),
                    "mae_mw": round(mae(scored["actual_mw"], scored[name]), 1),
                    "nmae": round(
                        nmae(scored["actual_mw"], scored[name], scored["capacity_mw"]), 5
                    ),
                }
            )
    return results.round(1), pd.DataFrame(rows, columns=["day", "forecast", "mae_mw", "nmae"])


def main() -> None:
    settings = load_settings()
    now = pd.Timestamp.now(tz="UTC")
    fetch_latest(now.date(), settings)
    for report in storage.build_database(settings).values():
        print(str(report).splitlines()[0])

    path = PUBLISHED_DIR / "forecasts.csv"
    con = storage.connect(read_only=True)
    try:
        forecast = make_forecast(con, now)
        added = add_forecast(forecast, path)
        results, metrics = score(con, read_forecasts(path), settings)
    finally:
        con.close()
    results.to_csv(PUBLISHED_DIR / "results.csv", lineterminator="\n")
    metrics.to_csv(PUBLISHED_DIR / "metrics.csv", index=False, lineterminator="\n")

    day = f"{forecast.index[0]:%Y-%m-%d}"
    if added:
        peak = forecast["solarcast_mw"]
        print(f"Forecast for {day}: peak {peak.max():,.0f} MW at {peak.idxmax():%H:%M} UTC")
        if forecast["late"].iloc[0]:
            print("Marked as late: made after 08:00 UTC")
    else:
        print(f"{day} already has a forecast, kept it")
    print(f"Days scored so far: {metrics['day'].nunique()}")


if __name__ == "__main__":
    main()
