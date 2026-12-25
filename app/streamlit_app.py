"""Dashboard: tomorrow's forecast and how good past forecasts were.

    streamlit run app/streamlit_app.py

Only reads the small CSV files in published/, which the daily job updates.
It never downloads data or runs the model itself. Times are stored in UTC
and shown in German time.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PUBLISHED = Path(os.environ.get("PUBLISHED_DIR", Path(__file__).parents[1] / "published"))
REPO_URL = "https://github.com/FarisAsem/SolarCast"
BERLIN = "Europe/Berlin"
DAYS_SHOWN = 30

# Every forecast keeps its name and color in all charts.
STYLE = {
    "actual": ("Actual", "#191919"),
    "solarcast": ("SolarCast", "#257de0"),
    "official": ("Official forecast", "#f47230"),
    "seasonal_naive": ("Average of the last 7 days", "#00b894"),
    "persistence": ("Same as the last full day", "#9a9a9a"),
}
GRID, MUTED = "#e7e7e7", "#666666"


def read(name: str, dates: list[str]) -> pd.DataFrame:
    """One CSV from published/, or an empty table if it doesn't exist yet."""
    path = PUBLISHED / name
    return pd.read_csv(path, parse_dates=dates) if path.exists() else pd.DataFrame()


def line_chart(lines: dict[str, pd.Series], unit: str, value_format: str) -> go.Figure:
    """Line chart with one line per entry of STYLE used as a key in `lines`."""
    figure = go.Figure()
    for key, series in lines.items():
        name, color = STYLE[key]
        figure.add_scatter(
            x=series.index,
            y=series,
            name=name,
            mode="lines+markers" if len(series) < 15 else "lines",
            line={"color": color, "width": 2},
            marker={"size": 8},
            hovertemplate=f"%{{y:{value_format}}} {unit}",
        )
    figure.update_layout(
        height=360,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        hovermode="x unified",
        showlegend=len(lines) > 1,
        legend={"orientation": "h", "y": -0.15, "x": 0},
        yaxis={"rangemode": "tozero", "gridcolor": GRID, "title": unit, "color": MUTED},
        xaxis={"showgrid": False, "color": MUTED},
    )
    return figure


def show_next_forecast(forecasts: pd.DataFrame) -> None:
    """The newest forecast as three key figures and a chart."""
    newest = forecasts[forecasts["made_at"] == forecasts["made_at"].max()]
    power_gw = newest.set_index("hour_utc")["solarcast_mw"] / 1000
    power_gw.index = power_gw.index.tz_convert(BERLIN)
    made_at = newest["made_at"].iloc[0].tz_convert(BERLIN)
    day = newest["hour_utc"].iloc[12]

    st.header(f"Forecast for {day:%A}, {day.day} {day:%B %Y}")
    peak, energy, share = st.columns(3)
    peak.metric("Highest hour", f"{power_gw.max():.1f} GW")
    peak.caption(f"from {power_gw.idxmax():%H:%M} German time")
    energy.metric("Whole day", f"{power_gw.sum():.0f} GWh")
    energy.caption("solar energy")
    capacity_gw = newest["capacity_mw"].iloc[0] / 1000
    share.metric("Of installed capacity", f"{power_gw.max() / capacity_gw:.0%}")
    share.caption("in the highest hour")

    st.plotly_chart(line_chart({"solarcast": power_gw}, "GW", ".1f"), width="stretch")
    late = " It was made later than planned (after 08:00 UTC)." if newest["late"].any() else ""
    st.caption(f"Made on {made_at.day} {made_at:%B} at {made_at:%H:%M} German time.{late}")


def show_live_results(results: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Forecasts of the last days against what really happened."""
    st.header("How good were the last forecasts?")
    if metrics.empty:
        st.info("The first automatic forecast is still waiting for its real values.")
        return

    first_day = metrics["day"].max() - pd.Timedelta(days=DAYS_SHOWN - 1)
    recent = metrics[metrics["day"] >= first_day]
    average = recent.groupby("forecast")["mae_mw"].mean()
    n_days = recent["day"].nunique()

    columns = st.columns(3)
    for column, key in zip(columns, ["solarcast", "official", "persistence"]):
        column.metric(STYLE[key][0], f"{average[key]:,.0f} MW")
    st.caption(
        f"Average error per daylight hour over {n_days} day{'s' if n_days > 1 else ''}. "
        "Lower is better."
    )

    hourly = results[results["hour_utc"].dt.tz_localize(None) >= first_day].set_index("hour_utc")
    hourly.index = hourly.index.tz_convert(BERLIN)
    lines = {key: hourly[f"{key}_mw"] / 1000 for key in ["actual", "solarcast", "official"]}
    st.plotly_chart(line_chart(lines, "GW", ".1f"), width="stretch")


def show_backtest(backtest: pd.DataFrame) -> None:
    """Monthly error in the backtest."""
    by_month = backtest.pivot(index="month", columns="forecast", values="nmae") * 100
    st.header("12-month backtest")
    st.write(
        "Before going live, the model was tested month by month, each time trained only on "
        "earlier data. The chart shows the average error as a share of installed capacity. "
        "Lower is better."
    )
    keys = ["solarcast", "official", "seasonal_naive", "persistence"]
    st.plotly_chart(line_chart({key: by_month[key] for key in keys}, "%", ".1f"), width="stretch")
    with st.expander("Show as a table"):
        table = by_month[keys].rename(columns={key: STYLE[key][0] for key in keys})
        table.index = table.index.strftime("%B %Y").rename("Month")
        st.dataframe(table.style.format("{:.1f} %"), width="stretch")
    st.caption(
        "The official forecast comes from the grid operators. It is published about 10 hours "
        "after SolarCast's planned forecast time, so it can use newer weather data."
    )


def main() -> None:
    st.set_page_config(page_title="SolarCast DE", page_icon="☀️")
    st.title("SolarCast DE")
    st.write(
        "How much solar power will Germany generate tomorrow? Two machine-learning models "
        f"answer that every morning from weather forecasts. [How it works]({REPO_URL})"
    )

    forecasts = read("forecasts.csv", ["hour_utc", "made_at"])
    if forecasts.empty:
        st.info("No forecast has been made yet.")
    else:
        show_next_forecast(forecasts)
        show_live_results(read("results.csv", ["hour_utc"]), read("metrics.csv", ["day"]))
    backtest = read("backtest.csv", ["month"])
    if not backtest.empty:
        show_backtest(backtest)

    st.divider()
    st.caption(
        "Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de) and "
        "[Open-Meteo.com](https://open-meteo.com), both "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted and combined."
    )


main()
