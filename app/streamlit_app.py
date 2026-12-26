"""Dashboard: tomorrow's forecast and how good the forecasts are.

    streamlit run app/streamlit_app.py

Only reads the small CSV files in published/, which the daily job and the
backtest write. It never downloads data or runs the model itself. Times are
stored in UTC and shown in German time.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PUBLISHED = Path(os.environ.get("PUBLISHED_DIR", Path(__file__).parents[1] / "published"))
REPO_URL = "https://github.com/FarisAsem/SolarCast"
BERLIN = "Europe/Berlin"
DAYS_SHOWN = 30
SEASON_DAYS = 10  # "this time of year" = up to 10 days before or after

# Every line and bar keeps its name and color in all charts.
STYLE = {
    "actual": ("Actual", "#191919"),
    "solarcast": ("SolarCast", "#257de0"),
    "official": ("Official forecast", "#f47230"),
    "seasonal_naive": ("Average of the last 7 days", "#9a9a9a"),
    "persistence": ("Same as the last full day", "#9a9a9a"),
    "last_year": ("Average day at this time last year", "#9a9a9a"),
}
GRID, INK, MUTED = "#e7e7e7", "#191919", "#4d4d4d"
FONT_SIZE = 15


def read(name: str, dates: list[str]) -> pd.DataFrame:
    """One CSV from published/, or an empty table if it doesn't exist yet."""
    path = PUBLISHED / name
    return pd.read_csv(path, parse_dates=dates) if path.exists() else pd.DataFrame()


def in_german_time(table: pd.DataFrame) -> pd.DataFrame:
    """Use the column hour_utc as index, converted to German time."""
    table = table.set_index("hour_utc")
    table.index = table.index.tz_convert(BERLIN)
    return table


def long_date(day: pd.Timestamp | dt.date) -> str:
    return f"{day:%A}, {day.day} {day:%B %Y}"


# --- charts ------------------------------------------------------------------


def show_chart(figure: go.Figure, height: int) -> None:
    """Shared look. Zooming is off, so that scrolling works on a phone."""
    figure.update_layout(
        height=height,
        hoverlabel={"font": {"size": FONT_SIZE}},
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        dragmode=False,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "x": 0,
            "font": {"size": FONT_SIZE},
        },
    )
    figure.update_xaxes(tickfont={"size": FONT_SIZE})
    figure.update_yaxes(tickfont={"size": FONT_SIZE})
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def show_lines(lines: dict[str, pd.Series], unit: str, time_format: str = "%H:%M") -> None:
    """Line chart with one line per entry of STYLE used as a key in `lines`."""
    figure = go.Figure()
    for key, series in lines.items():
        name, color = STYLE[key]
        figure.add_scatter(
            x=series.index,
            y=series,
            name=name,
            mode="lines",
            line={"color": color, "width": 3},
            hovertemplate=f"%{{y:.1f}} {unit}",
        )
    figure.update_layout(
        hovermode="x unified",
        showlegend=len(lines) > 1,
        yaxis={"rangemode": "tozero", "gridcolor": GRID, "ticksuffix": f" {unit}", "color": MUTED},
        xaxis={"showgrid": False, "color": MUTED, "tickformat": time_format},
    )
    show_chart(figure, height=360)


def show_bars(values: dict[str, float]) -> None:
    """One labeled bar per forecast, the best one at the top."""
    keys = sorted(values, key=values.get, reverse=True)  # plotly draws from the bottom up
    figure = go.Figure(
        go.Bar(
            x=[values[key] for key in keys],
            y=[STYLE[key][0] + "  " for key in keys],
            orientation="h",
            marker={"color": [STYLE[key][1] for key in keys], "cornerradius": 4},
            text=[f" {values[key] / 1000:.2f} GW" for key in keys],
            textposition="outside",
            textfont={"color": INK, "size": FONT_SIZE},
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        bargap=0.4,
        xaxis={"visible": False, "range": [0, max(values.values()) * 1.6]},
        yaxis={"color": INK},
    )
    show_chart(figure, height=220)


def show_numbers(numbers: dict[str, str]) -> None:
    """Key figures side by side. On a phone they wrap instead of filling the screen."""
    with st.container(horizontal=True):
        for label, value in numbers.items():
            st.metric(label, value, border=True, width="content")


def show_errors(errors: pd.Series) -> None:
    """Average error of the main forecasts."""
    keys = ["solarcast", "official", "persistence"]
    show_numbers({STYLE[key][0]: f"{errors[key] / 1000:.2f} GW" for key in keys})


# --- sections of the page ----------------------------------------------------


def same_time_last_year(backtest: pd.DataFrame, day: dt.date) -> pd.Series:
    """Average generation per German hour around the same date in the backtest, in GW."""
    if backtest.empty:
        return pd.Series(dtype=float)
    distance = abs(backtest.index.day_of_year - day.timetuple().tm_yday)
    nearby = backtest[(distance <= SEASON_DAYS) | (distance >= 365 - SEASON_DAYS)]
    n_days = len(set(nearby.index.date))
    # The backtest has no night hours, so a missing hour means zero.
    by_hour = nearby["actual_mw"].groupby(nearby.index.hour).sum() / n_days / 1000
    return by_hour.reindex(range(24), fill_value=0.0)


def describe_change(change: float) -> str:
    """The forecast compared with last year, in words."""
    if abs(change) < 0.05:
        return "About as much solar power as on an **average day at this time last year**."
    word = "more" if change > 0 else "less"
    return (
        f"**{abs(change):.0%} {word}** solar power than on an average day at this time last year."
    )


def show_next_forecast(forecasts: pd.DataFrame, backtest: pd.DataFrame) -> None:
    """The newest forecast as key figures and a chart."""
    newest = in_german_time(forecasts[forecasts["made_at"] == forecasts["made_at"].max()])
    power = newest["solarcast_mw"] / 1000
    made_at = newest["made_at"].iloc[0].tz_convert(BERLIN)
    day = power.index[12].date()
    last_year = same_time_last_year(backtest, day)

    st.header(f"Forecast for {long_date(day)}")
    lines = {}
    if last_year.sum() > 0:
        change = power.sum() / last_year.sum() - 1
        st.markdown(describe_change(change))
        lines["last_year"] = pd.Series(last_year[power.index.hour].to_numpy(), power.index)
    lines["solarcast"] = power  # last, so that it is drawn on top
    capacity = newest["capacity_mw"].iloc[0] / 1000
    show_numbers(
        {
            f"Highest hour ({power.idxmax():%H:%M})": f"{power.max():.1f} GW",
            "Whole day": f"{power.sum():.0f} GWh",
            "Share of capacity": f"{power.max() / capacity:.0%}",
        }
    )

    # Leave out the night, but keep one hour of zero on each side.
    generating = pd.concat(lines, axis=1).max(axis=1).gt(0)
    day_hours = generating | generating.shift(1, fill_value=False)
    day_hours |= generating.shift(-1, fill_value=False)
    show_lines({key: line[day_hours] for key, line in lines.items()}, "GW")
    late = " This is later than planned." if newest["late"].any() else ""
    st.caption(
        "Times are German time. 1 GW is about the output of one large power plant. "
        f"Forecast made on {made_at.day} {made_at:%B} at {made_at:%H:%M}.{late}"
    )


def show_live_results(results: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Forecasts of the last days against what really happened."""
    first_day = metrics["day"].max() - pd.Timedelta(days=DAYS_SHOWN - 1)
    recent = metrics[metrics["day"] >= first_day]
    average = recent.groupby("forecast")["mae_mw"].mean()
    n_days = recent["day"].nunique()

    st.header("The last forecasts")
    st.write(f"Average error over {n_days} day{'s' if n_days > 1 else ''}. Lower is better.")
    show_errors(average)
    hourly = results[results["hour_utc"].dt.tz_localize(None) >= first_day]
    hourly = in_german_time(hourly) / 1000
    lines = {key: hourly[f"{key}_mw"] for key in ["actual", "solarcast", "official"]}
    show_lines(lines, "GW", time_format="%d %b")


def show_score(errors: pd.DataFrame, is_live: bool) -> None:
    """The main result of the backtest. `errors` holds one row per daylight hour."""
    average = errors.mean()
    st.header("How good is it?")
    st.markdown(
        f"SolarCast's average error is **{1 - average['solarcast'] / average['persistence']:.0%} "
        "smaller** than simply repeating the last full day."
    )
    show_bars(average.to_dict())
    st.markdown(
        "The grid operators' official forecast is still better. It comes out about 10 hours "
        "later, so it can use newer weather data."
    )
    first, last = errors.index[0], errors.index[-1]
    st.caption(
        f"Average error per daylight hour, {first:%B %Y} to {last:%B %Y}, in a backtest: every "
        "month was forecast by a model that had only seen earlier data."
        + ("" if is_live else " Scores of the live forecasts will follow.")
    )


def interesting_days(backtest: pd.DataFrame, errors: pd.DataFrame) -> dict[str, dt.date]:
    """Days picked by a rule, not by eye."""
    error = errors["solarcast"].groupby(errors.index.date).mean().sort_values()
    energy = backtest["actual_mw"].groupby(backtest.index.date).sum()
    return {
        "Typical day": error.index[len(error) // 2],
        "Biggest miss": error.index[-1],
        "Most solar power": energy.idxmax(),
        "Least solar power": energy.idxmin(),
    }


def show_day_explorer(backtest: pd.DataFrame, errors: pd.DataFrame) -> None:
    """Pick any day of the backtest and compare the forecasts with reality."""
    st.header("Pick a day")
    st.write("Compare the forecasts with what really happened.")
    days = interesting_days(backtest, errors)
    if "day" not in st.session_state:
        st.session_state["day"] = days["Typical day"]

    with st.container(horizontal=True):
        for label, day in days.items():
            # A callback runs before the date field is drawn, so it can set its value.
            st.button(label, on_click=lambda chosen=day: st.session_state.update(day=chosen))
    first, last = backtest.index[0].date(), backtest.index[-1].date()
    st.date_input("Day", min_value=first, max_value=last, key="day", format="DD/MM/YYYY")
    day = st.session_state["day"]

    hourly = backtest[backtest.index.date == day] / 1000
    if hourly.empty:
        st.info("There is no data for this day.")
        return
    error = errors[errors.index.date == day].mean()
    difference = (hourly["solarcast_mw"].sum() / hourly["actual_mw"].sum() - 1) * 100
    direction = "too high" if difference > 0 else "too low"
    st.subheader(long_date(day))
    st.markdown(
        f"Germany generated **{hourly['actual_mw'].sum():.0f} GWh** of solar energy. "
        f"SolarCast's total for the day was {abs(difference):.0f}% {direction}."
    )
    show_lines({key: hourly[f"{key}_mw"] for key in ["actual", "solarcast", "official"]}, "GW")
    st.write("Average error on this day. Lower is better.")
    show_errors(error)


def show_months(by_month: pd.DataFrame) -> None:
    """Monthly error in the backtest, as a share of installed capacity."""
    table = by_month.pivot(index="month", columns="forecast", values="nmae") * 100
    keys = ["solarcast", "official", "seasonal_naive", "persistence"]
    with st.expander("Results for every month"):
        st.write("Average error as a share of all installed solar capacity. Lower is better.")
        chart = {key: table[key] for key in ["solarcast", "official", "persistence"]}
        show_lines(chart, "%", time_format="%b %Y")
        table = table[keys].rename(columns={key: STYLE[key][0] for key in keys})
        table.index = table.index.strftime("%B %Y").rename("Month")
        st.dataframe(table.style.format("{:.1f} %"), width="stretch")


def show_method() -> None:
    st.header("How it works")
    st.markdown(
        "1. **Weather:** collect forecasts of sun, clouds, temperature and snow for 10 places.\n"
        "2. **Two models:** decision trees (LightGBM) and a neural network (LSTM) each predict "
        "the solar power. Take the average.\n"
        "3. **Correction:** if the last three weeks were forecast too high or too low, adjust.\n"
        "4. **Fair test:** use only data from before 08:00 UTC on the previous day.\n\n"
        f"[Code and full explanation]({REPO_URL}) · "
        f"[Where the errors come from]({REPO_URL}/blob/main/notebooks/02_error_analysis.ipynb)"
    )


def main() -> None:
    st.set_page_config(page_title="SolarCast DE", page_icon="☀️")
    st.title("SolarCast DE")
    st.write(
        "How much solar power will Germany generate tomorrow? Two machine-learning models "
        "answer that every day from weather forecasts."
    )

    forecasts = read("forecasts.csv", ["hour_utc", "made_at"])
    metrics = read("metrics.csv", ["day"])
    by_month = read("backtest.csv", ["month"])
    backtest = read("backtest_hourly.csv", ["hour_utc"])
    if not backtest.empty:
        backtest = in_german_time(backtest)

    if forecasts.empty:
        st.info("No forecast has been made yet.")
    else:
        show_next_forecast(forecasts, backtest)
    if not metrics.empty:
        show_live_results(read("results.csv", ["hour_utc"]), metrics)
    if not backtest.empty:
        errors = backtest.sub(backtest["actual_mw"], axis=0).abs().drop(columns="actual_mw")
        errors.columns = errors.columns.str.removesuffix("_mw")
        show_score(errors, is_live=not metrics.empty)
    if not by_month.empty:
        show_months(by_month)
    if not backtest.empty:
        show_day_explorer(backtest, errors)
    show_method()

    st.divider()
    st.caption(
        "Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de) and "
        "[Open-Meteo.com](https://open-meteo.com), both "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted and combined."
    )


main()
