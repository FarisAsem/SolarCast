"""Start page: the newest forecast, the weather behind it and how far to trust it."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import ui
from tables import (
    BERLIN,
    SIMILAR_DAYS,
    SIMILAR_HOURS,
    Data,
    likely_range,
    load,
    long_date,
    same_time_last_year,
    scores,
    without_night,
)


def show_status(newest: pd.DataFrame, day: dt.date) -> None:
    """One line that says whether the daily job works."""
    made_at = newest["made_at"].iloc[0].tz_convert(BERLIN)
    if day < dt.datetime.now(made_at.tz).date():
        color, text = "old", "Out of date: the newest forecast is missing"
    elif newest["late"].any():
        color, text = "late", "Made later than planned"
    else:
        color, text = "good", "Up to date"
    st.markdown(
        f'<div class="status"><span class="dot {color}"></span><b>{text}</b>'
        f"<span>Made on {made_at.day} {made_at:%B} at {made_at:%H:%M}</span>"
        "<span>New forecast every morning</span></div>",
        unsafe_allow_html=True,
    )


def show_next_day(newest: pd.DataFrame, day: dt.date, data: Data) -> pd.DataFrame:
    """The dark panel. Returns the hours it shows, for the table below."""
    hours = newest[["solarcast"]].copy()
    by_hour = same_time_last_year(data.backtest, day)
    hours["last_year"] = by_hour.reindex(hours.index.hour, fill_value=0.0).to_numpy()
    power, peak = hours["solarcast"], hours["solarcast"].idxmax()

    energy = pd.Series([power.sum()])
    energy_note = peak_note = ""
    has_range = not data.backtest.empty
    if has_range:
        hours = hours.join(likely_range(power, data.backtest, SIMILAR_HOURS))
        days = data.backtest.groupby(data.backtest.index.date).sum()
        low, high = likely_range(energy, days, SIMILAR_DAYS).iloc[0]
        energy_note = f"Likely between {low:.0f} and {high:.0f} GWh"
        peak_note = f"Likely {hours['low'][peak]:.1f} to {hours['high'][peak]:.1f} GW"
    hours = without_night(hours)

    with st.container(key="hero"):
        numbers, chart = st.columns([1, 1.8], gap="medium", vertical_alignment="center")
        with numbers:
            st.header(long_date(day, year=False), anchor=False)
            st.markdown(
                '<div class="big"><div class="label">Expected solar energy</div>'
                f'<div class="value">{energy[0]:.0f} GWh</div>'
                f'<div class="note">{energy_note}</div></div>',
                unsafe_allow_html=True,
            )
        with chart:
            bounds = hours[["low", "high"]] if has_range else None
            ui.show_forecast(hours["solarcast"], bounds, hours["last_year"])
        capacity = newest["capacity"].iloc[0]
        stats = [
            (f"Highest hour ({peak:%H:%M})", f"{power.max():.1f} GW", peak_note),
            (
                "Share of capacity",
                f"{power.max() / capacity:.0%}",
                f"In that hour, of {capacity:.0f} GW installed",
            ),
        ]
        if hours["last_year"].sum() > 0:
            change = energy[0] / hours["last_year"].sum() - 1
            stats.append(("Compared with last year", f"{change:+.0%}", "Average day at this time"))
        ui.show_stats(stats)
    st.caption(
        "Times are German time. 1 GW is about the output of one large power plant. "
        "The real value should be inside the likely range 8 out of 10 times, in winter less often."
    )
    return hours


def show_weather(weather: pd.DataFrame) -> None:
    """Map with the sunshine per place."""
    places = weather.groupby("location").agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        sun=("shortwave_radiation", lambda watts: watts.sum() / 1000),
        cloud_cover=("cloud_cover", "mean"),
        temperature_2m=("temperature_2m", "max"),
    )
    with ui.panel(
        "weather", "Weather behind the forecast", "Sun energy over the whole day in kWh per m²"
    ):
        ui.show_map(places)
        st.caption(
            f"Sunniest: {places['sun'].idxmax().title()}. Average of the 10 places: "
            f"{places['cloud_cover'].mean():.0f}% clouds, up to "
            f"{places['temperature_2m'].mean():.0f} °C."
        )


def show_models(newest: pd.DataFrame) -> None:
    """The two models next to the final forecast."""
    lines = without_night(newest[["lgbm", "lstm", "solarcast"]])
    distance = (lines["lgbm"] - lines["lstm"]).abs()
    with ui.panel(
        "models", "The two models", "SolarCast is their average, then corrected for recent errors"
    ):
        ui.show_lines(lines, height=390)
        st.caption(f"They differ most at {distance.idxmax():%H:%M}, by {distance.max():.1f} GW.")


def show_table(hours: pd.DataFrame, day: dt.date) -> None:
    names = {
        "solarcast": "Forecast",
        "low": "Low",
        "high": "High",
        "last_year": "Last year",
    }
    table = hours[[name for name in names if name in hours]].rename(columns=names).round(2)
    table.index = table.index.strftime("%H:%M").rename("Hour")
    with ui.panel("table", "Hour by hour", "In GW. Low and high are the likely range"):
        st.dataframe(table.style.format("{:.1f}"), width="stretch", height="content")
        ui.show_download(table, f"solarcast_{day}.csv")


def show_trust(data: Data) -> None:
    """Short version of the page Accuracy."""
    table = scores(data.backtest)
    with ui.panel("trust", "How good is it?", "Average error in a test over one year"):
        st.markdown(
            f"SolarCast's error is **{table['better']['solarcast']:.0%} smaller** than simply "
            "repeating the last full day."
        )
        ui.show_errors(table["mae"], [*ui.MAIN_FORECASTS, "seasonal_naive"])
        st.markdown(
            "The grid operators' official forecast is still better. It comes out about 10 "
            "hours later, so it can use newer weather data."
        )
        st.page_link("views/accuracy.py", label="All results", icon=":material/arrow_forward:")


data = load()
st.title("Solar power forecast for Germany", anchor=False)
if data.forecasts.empty:
    st.info("No forecast has been made yet.")
    st.stop()

newest = data.forecasts[data.forecasts["made_at"] == data.forecasts["made_at"].max()]
day = newest.index[12].date()
show_status(newest, day)
hours = show_next_day(newest, day, data)

left, right = st.columns(2, gap="small")
if not data.weather.empty and data.weather.index[12].date() == day:
    with left:
        show_weather(data.weather)
    if newest["lstm"].notna().all():
        with right:
            show_models(newest)
    left, right = st.columns(2, gap="small")
with left:
    show_table(hours, day)
if not data.backtest.empty:
    with right:
        show_trust(data)
