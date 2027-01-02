"""Turn weather, sun position, calendar and past generation into model inputs.

One row per hour, indexed by hour_utc (the *start* of the hour, like the
generation data). Every feature for target day D must already be known at
~08:00 UTC on D-1:

- Weather: forecasts, never observations. The main one is ECMWF's run from
  00:00 UTC on D-1 (ingest/morning_run.py). A second one was made 48 hours
  ahead (ingest/open_meteo.py). They make partly different mistakes, so the
  models do better with both than with either one.
- Sun position and calendar: can be calculated years ahead.
- Past generation: only up to D-2, the last complete day. Reuses the lags
  from baselines.py, so there is one tested definition of "last full day".
"""

from __future__ import annotations

import duckdb
import pandas as pd
import pvlib

from solarcast.baselines import (
    LAST_FULL_DAY_LAG_DAYS,
    load_hourly_series,
    persistence,
    seasonal_naive,
)
from solarcast.config import Location, load_settings
from solarcast.evaluate import capacity_for_hours, daylight_mask
from solarcast.ingest.open_meteo import PRECEDING_HOUR_VARIABLES

TARGET = "capacity_factor"

INSTANT_VARIABLES = ["cloud_cover", "temperature_2m"]
WEATHER_VARIABLES = PRECEDING_HOUR_VARIABLES + INSTANT_VARIABLES

# What the models also get from the 48-hour forecast, with this ending.
OLDER_VARIABLES = ["shortwave_radiation", "cloud_cover"]
OLDER = "_48h"

# Below this clear-sky radiation (W/m2) the sun is so low that dividing by
# it gives meaningless ratios.
MIN_CLEAR_SKY = 20

# Look-back windows in days, chosen on months before the test year.
SNOW_DAYS = (3, 7)
YIELD_DAYS = (7, 30)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Country means of every weather variable, plus radiation per location.

    `weather` is a long table [location, hour_utc, ...]. A mean is NaN if any
    location is missing, so it always covers the same places.
    """
    columns = {}
    for variable in WEATHER_VARIABLES:
        by_location = weather.pivot(index="hour_utc", columns="location", values=variable)
        if variable in PRECEDING_HOUR_VARIABLES:
            # The value stamped 11:00 covers 10:00-11:00. Our hours are
            # labelled by their start, so move it to 10:00.
            by_location = by_location.shift(-1, freq="h").reindex(by_location.index)
        columns[variable] = by_location.mean(axis=1, skipna=False)
        if variable == "shortwave_radiation":
            for location in by_location:
                columns[f"radiation_{location}"] = by_location[location]
    return pd.DataFrame(columns)


def solar_features(hours: pd.DatetimeIndex, locations: tuple[Location, ...]) -> pd.DataFrame:
    """Sun height and cloudless-sky radiation, averaged over the locations.

    Calculated for the middle of each hour. The Haurwitz clear-sky model
    needs nothing but the sun's position.
    """
    mid_hour = hours + pd.Timedelta(minutes=30)
    elevation, clear_sky = 0.0, 0.0
    for loc in locations:
        position = pvlib.solarposition.get_solarposition(mid_hour, loc.lat, loc.lon)
        elevation += position["elevation"].to_numpy() / len(locations)
        haurwitz = pvlib.clearsky.haurwitz(position["apparent_zenith"])
        clear_sky += haurwitz["ghi"].to_numpy() / len(locations)
    return pd.DataFrame(
        {"solar_elevation": elevation, "clear_sky_radiation": clear_sky}, index=hours
    )


def calendar_features(hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour, day of the year and weekend flag.

    Plain numbers, because tree models split on thresholds. day_of_year also
    lets the model learn that SMARD's yearly capacity figure gets more and
    more out of date until the January update. Weekends follow the German
    calendar, so they are read off in German time.
    """
    return pd.DataFrame(
        {
            "hour": hours.hour,
            "day_of_year": hours.day_of_year,
            "is_weekend": (hours.tz_convert("Europe/Berlin").day_of_week >= 5).astype(int),
        },
        index=hours,
    )


def snow_features(snowfall: pd.Series) -> pd.DataFrame:
    """Forecast snowfall (cm) added up over the last few days.

    Snow keeps covering the panels after it has stopped falling, which the
    snowfall of a single hour can't show.
    """
    return pd.DataFrame({f"snow_{n}d": snowfall.rolling(f"{n}D").sum() for n in SNOW_DAYS})


def recent_yield(radiation: pd.Series, past_mw: pd.Series) -> pd.DataFrame:
    """MW generated per unit of forecast radiation over the last full days.

    Low when snow covers the panels or plants are switched off, high when
    more panels exist than the yearly capacity figure says. For target day D
    the newest day used is D-2.
    """
    past = pd.DataFrame({"generated": past_mw, "radiation": radiation}).dropna()
    daily = past.groupby(past.index.floor("D")).sum()
    days = radiation.index.floor("D")
    daily = daily.reindex(pd.date_range(days.min(), days.max(), freq="D"))

    columns = {}
    for n in YIELD_DAYS:
        window = daily.rolling(n, min_periods=1).sum().shift(LAST_FULL_DAY_LAG_DAYS)
        columns[f"yield_{n}d"] = (window["generated"] / window["radiation"]).reindex(days)
    return pd.DataFrame(
        {name: column.to_numpy() for name, column in columns.items()}, radiation.index
    )


def past_features(
    radiation: pd.Series,
    past_mw: pd.Series,
    capacity_mw: pd.Series,
    locations: tuple[Location, ...],
) -> pd.DataFrame:
    """What the past generation says about each hour of `radiation`.

    Everything is divided by the capacity of the *target* day. With the
    capacity of its own day, the yearly update on 1 January would look like
    a sudden change of the weather or the panels.
    """
    hours = radiation.index
    past = recent_yield(radiation, past_mw)
    past["last_full_day"] = persistence(past_mw, target_index=hours)
    past["last_7_full_days"] = seasonal_naive(past_mw, target_index=hours)
    return use_newest_full_day(past, past_mw, locations).div(capacity_mw.reindex(hours), axis=0)


def use_newest_full_day(
    past: pd.DataFrame, past_mw: pd.Series, locations: tuple[Location, ...]
) -> pd.DataFrame:
    """If D-2 isn't published yet, look back from the newest full day instead.

    SMARD is sometimes days late. Every column in `past` looks back from D-2,
    so day D then gets the row of the last day whose D-2 was complete. Without
    this, the models would get gaps they have hardly seen in training. A day
    is complete once all its daylight hours have a value.
    """
    days = past.index.floor("D")
    lag = pd.Timedelta(days=LAST_FULL_DAY_LAG_DAYS)
    look_back = pd.date_range(days.min() - lag, days.max() + pd.Timedelta(hours=23), freq="h")
    known = past_mw.reindex(look_back).notna() | ~daylight_mask(look_back, locations)
    complete = known.groupby(look_back.floor("D")).all()

    # On a complete day only night hours can be missing, and they are 0.
    past = past.assign(last_full_day=past["last_full_day"].fillna(0))
    past[~complete.reindex(days - lag).to_numpy()] = float("nan")
    return past.groupby(past.index.hour).ffill()


def clear_sky_index(radiation: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """Forecast radiation as a share of a cloudless sky's radiation.

    1 = cloudless, near 0 = heavy cloud. Tells the model how cloudy it is
    separately from how high the sun is.
    """
    return (radiation / clear_sky.where(clear_sky > MIN_CLEAR_SKY)).clip(upper=1.5)


def older_weather_features(older_weather: pd.DataFrame, clear_sky: pd.Series) -> pd.DataFrame:
    """Country means of the 48-hour forecast, for the hours of `clear_sky`."""
    older = weather_features(older_weather)[OLDER_VARIABLES].reindex(clear_sky.index)
    older["clear_sky_index"] = clear_sky_index(older["shortwave_radiation"], clear_sky)
    return older.add_suffix(OLDER)


def build_features(
    weather: pd.DataFrame,
    past_mw: pd.Series,
    capacity_mw: pd.Series,
    locations: tuple[Location, ...],
    older_weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All model inputs, one row per hour in `weather`.

    Works for training and for tomorrow's forecast: hours in `weather` may
    lie beyond the end of `past_mw`, the generation so far. Include at least 32
    days of weather before the target day, so the look-back windows are filled.
    `capacity_mw` is the installed capacity for every hour in `weather`.
    `older_weather` adds a few columns from a second, older forecast.
    """
    features = weather_features(weather)
    hours = features.index
    features = features.join([solar_features(hours, locations), calendar_features(hours)])

    clear_sky = features["clear_sky_radiation"]
    features["clear_sky_index"] = clear_sky_index(features["shortwave_radiation"], clear_sky)

    past = past_features(features["shortwave_radiation"], past_mw, capacity_mw, locations)
    features = features.join([snow_features(features["snowfall"]), past])
    if older_weather is not None:
        features = features.join(older_weather_features(older_weather, clear_sky))
    return features


def load_features(con: duckdb.DuckDBPyConnection, morning_run: bool = True) -> pd.DataFrame:
    """Features for every hour with a weather row, plus the target.

    The target is NaN where generation isn't known yet, such as tomorrow.
    With `morning_run=False` only the 48-hour weather is used. That is the
    fallback for a day on which the newer forecast is missing.
    """
    actual_mw = load_hourly_series(con, "actuals")
    capacity = con.execute("SELECT month, installed_mw FROM capacity").df()
    weather, older_weather = con.execute("SELECT * FROM weather_da").df(), None
    if morning_run:
        weather, older_weather = con.execute("SELECT * FROM weather_morning").df(), weather

    hours = pd.DatetimeIndex(weather["hour_utc"].unique()).sort_values()
    capacity_mw = capacity_for_hours(capacity, hours)
    data = build_features(weather, actual_mw, capacity_mw, load_settings().locations, older_weather)
    data[TARGET] = actual_mw.reindex(data.index) / capacity_mw
    return data


def with_weather(data: pd.DataFrame) -> pd.DataFrame:
    """Only the hours with complete weather: drops gaps and the archive's edges."""
    older = [f"{variable}{OLDER}" for variable in OLDER_VARIABLES]
    return data.dropna(subset=[*WEATHER_VARIABLES, *data.columns.intersection(older)])


def load_model_data(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The hours of load_features() that have both weather and target.

    Ready for evaluate.walk_forward(data, TARGET, ...). Multiply predictions
    by installed capacity to get MW.
    """
    return with_weather(load_features(con)).dropna(subset=[TARGET])
