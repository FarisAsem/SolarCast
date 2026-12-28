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
DAYS_SCORED = 30  # live results: average over this many days ...
DAYS_DRAWN = 5  # ... and a chart of the newest ones
DAYS_ENOUGH = 14  # with fewer days, the page says that they show little
SEASON_DAYS = 10  # "this time of year" = up to 10 days before or after

# Every line and bar keeps its name and color in all charts. Orange and blue
# are easy to tell apart for color-blind people too.
STYLE = {
    "actual": ("What really happened", "#14202e"),
    "solarcast": ("SolarCast", "#e8710a"),
    "official": ("Official forecast", "#2a6fd6"),
    "seasonal_naive": ("Average of the last 7 days", "#a3adba"),
    "persistence": ("Same as the last full day", "#a3adba"),
}
MAIN_FORECASTS = ["solarcast", "official", "persistence"]
GRID, MUTED = "#e3e8ee", "#536274"
SUN, SKY_GRID, SKY_TEXT = "#f2a01e", "rgba(255,255,255,0.12)", "#b4c3d6"  # on the dark panel
FONT_SIZE = 14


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


def without_night(lines: pd.DataFrame) -> pd.DataFrame:
    """Leave out the dark hours, but keep one hour of zero on each side."""
    generating = lines.max(axis=1).gt(0)
    before = generating.shift(-1, fill_value=False)
    after = generating.shift(1, fill_value=False)
    return lines[generating | before | after]


# --- charts ------------------------------------------------------------------


def show_chart(figure: go.Figure, height: int, grid: str = GRID, text: str = MUTED) -> None:
    """Shared look. Zooming is off, so that scrolling works on a phone."""
    font = {"family": "Source Sans, sans-serif", "size": FONT_SIZE, "color": text}
    figure.update_layout(
        height=height,
        hovermode="x unified",
        hoverlabel={"font": font | {"color": "#14202e"}, "bgcolor": "#ffffff"},
        margin={"l": 0, "r": 8, "t": 10, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "x": 0, "font": font},
    )
    # Invisible ticks keep some space between the labels and the lines.
    ticks = {"ticks": "outside", "ticklen": 8, "tickcolor": "rgba(0,0,0,0)", "tickfont": font}
    figure.update_xaxes(showgrid=False, automargin=True, **ticks)
    figure.update_yaxes(
        rangemode="tozero", gridcolor=grid, zeroline=False, automargin=True, **ticks
    )
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def show_lines(lines: pd.DataFrame, unit: str, time_format: str = "%H:%M") -> None:
    """Line chart with one line per column. The columns are keys of STYLE."""
    figure = go.Figure()
    for key, series in lines.items():
        name, color = STYLE[key]
        figure.add_scatter(
            x=series.index,
            y=series,
            name=name,
            mode="lines",
            line={"color": color, "width": 2.5},
            hovertemplate=f"%{{y:.1f}} {unit}",
        )
    figure.update_yaxes(ticksuffix=f" {unit}", nticks=6)
    figure.update_xaxes(tickformat=time_format, nticks=7)
    if time_format == "%d %b":  # several days: one label per day
        figure.update_xaxes(dtick=24 * 60 * 60 * 1000)
    show_chart(figure, height=340)


def show_errors(errors: pd.Series, keys: list[str]) -> None:
    """One bar per forecast with its average error in GW, the best one first."""
    errors = errors[keys].sort_values() / 1000
    rows = "".join(
        f'<div><div class="row"><span>{STYLE[key][0]}</span>'
        f'<span class="value">{error:.2f} GW</span></div>'
        f'<div class="bar" style="width:{error / errors.max():.1%};'
        f'background:{STYLE[key][1]}"></div></div>'
        for key, error in errors.items()
    )
    st.markdown(f'<div class="errors">{rows}</div>', unsafe_allow_html=True)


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


def draw_forecast(power: pd.Series, last_year: pd.Series) -> None:
    """Tomorrow's curve on the dark panel, with its highest hour marked."""
    figure = go.Figure()
    figure.add_scatter(
        x=power.index,
        y=power,
        name="Forecast",
        mode="lines",
        line={"color": SUN, "width": 3.5},
        fill="tozeroy",
        fillgradient={
            "type": "vertical",
            "colorscale": [[0, "rgba(242,160,30,0.02)"], [1, "rgba(242,160,30,0.45)"]],
        },
        hovertemplate="%{y:.1f} GW",
    )
    if last_year.sum() > 0:
        figure.add_scatter(
            x=power.index,
            y=last_year,
            name="Average day at this time last year",
            mode="lines",
            line={"color": "#8fa3bd", "width": 2},
            hovertemplate="%{y:.1f} GW",
        )
    figure.add_scatter(
        x=[power.idxmax()],
        y=[power.max()],
        mode="markers",
        marker={"color": SUN, "size": 13, "line": {"color": "#12243a", "width": 2}},
        showlegend=False,
        hoverinfo="skip",
    )
    figure.update_yaxes(ticksuffix=" GW", nticks=6)
    figure.update_xaxes(tickformat="%H:%M", nticks=7)
    show_chart(figure, height=360, grid=SKY_GRID, text=SKY_TEXT)


def show_next_forecast(forecasts: pd.DataFrame, backtest: pd.DataFrame) -> None:
    """The newest forecast: one big number, two smaller ones and the curve."""
    newest = in_german_time(forecasts[forecasts["made_at"] == forecasts["made_at"].max()])
    power = newest["solarcast_mw"] / 1000
    made_at = newest["made_at"].iloc[0].tz_convert(BERLIN)
    day = power.index[12].date()
    by_hour = same_time_last_year(backtest, day).reindex(power.index.hour, fill_value=0.0)
    last_year = pd.Series(by_hour.to_numpy(), power.index)

    with st.container(key="hero"):
        numbers, chart = st.columns([1, 1.7], gap="medium", vertical_alignment="center")
        with numbers:
            st.header(f"{day:%A}, {day.day} {day:%B}", anchor=False)
            with st.container(key="energy"):
                st.metric("Expected solar energy", f"{power.sum():.0f} GWh")
            if last_year.sum() > 0:
                st.markdown(describe_change(power.sum() / last_year.sum() - 1))
            with st.container(horizontal=True, gap="medium"):
                share = power.max() / (newest["capacity_mw"].iloc[0] / 1000)
                st.metric(
                    f"Peak at {power.idxmax():%H:%M}", f"{power.max():.1f} GW", width="content"
                )
                st.metric("Share of capacity", f"{share:.0%}", width="content")
        with chart:
            lines = without_night(pd.DataFrame({"power": power, "last_year": last_year}))
            draw_forecast(lines["power"], lines["last_year"])
        late = " This is later than planned." if newest["late"].any() else ""
        st.caption(
            f"Forecast made on {made_at.day} {made_at:%B} at {made_at:%H:%M}.{late} Times are "
            "German time. 1 GW is about the output of one large power plant."
        )


def show_live_results(results: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Forecasts of the last days against what really happened."""
    newest = metrics["day"].max()
    recent = metrics[metrics["day"] > newest - pd.Timedelta(days=DAYS_SCORED)]
    n_days = recent["day"].nunique()

    st.header("The last forecasts", anchor=False)
    period = f"over {n_days} days" if n_days > 1 else f"on {newest.day} {newest:%B}"
    few = " Too early to judge." if n_days < DAYS_ENOUGH else ""
    st.markdown(f"Average error of the live forecasts {period}.{few}")
    show_errors(recent.groupby("forecast")["mae_mw"].mean(), MAIN_FORECASTS)

    days = results["hour_utc"].dt.tz_localize(None).dt.normalize()
    drawn = results[(days > newest - pd.Timedelta(days=DAYS_DRAWN)) & (days <= newest)]
    lines = in_german_time(drawn)[["actual_mw", "solarcast_mw", "official_mw"]] / 1000
    lines.columns = lines.columns.str.removesuffix("_mw")
    one_day = days[drawn.index].nunique() == 1
    show_lines(without_night(lines) if one_day else lines, "GW", "%H:%M" if one_day else "%d %b")


def show_score(errors: pd.DataFrame, is_live: bool) -> None:
    """The main result of the backtest. `errors` holds one row per daylight hour."""
    average = errors.mean()
    st.header("How good is it?", anchor=False)
    st.markdown(
        f"Over a whole year, SolarCast's average error is "
        f"**{1 - average['solarcast'] / average['persistence']:.0%} smaller** than simply "
        "repeating the last full day."
    )
    show_errors(average, [*MAIN_FORECASTS, "seasonal_naive"])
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
    st.header("Pick a day", anchor=False)
    days = interesting_days(backtest, errors)
    if "day" not in st.session_state:
        st.session_state["day"] = days["Typical day"]

    with st.container(horizontal=True, vertical_alignment="bottom"):
        first, last = backtest.index[0].date(), backtest.index[-1].date()
        st.date_input(
            "Day",
            min_value=first,
            max_value=last,
            key="day",
            format="DD/MM/YYYY",
            label_visibility="collapsed",
            width=180,
        )
        for label, day in days.items():
            # A callback runs before the page is drawn again, so it can set the date field.
            st.button(label, on_click=lambda chosen=day: st.session_state.update(day=chosen))
    day = st.session_state["day"]

    hourly = backtest[backtest.index.date == day] / 1000
    if hourly.empty:
        st.info("There is no data for this day.")
        return
    text, chart = st.columns([1, 1.8], gap="medium")
    with text:
        difference = (hourly["solarcast_mw"].sum() / hourly["actual_mw"].sum() - 1) * 100
        direction = "too high" if difference > 0 else "too low"
        st.subheader(long_date(day), anchor=False)
        st.markdown(
            f"Germany generated **{hourly['actual_mw'].sum():.0f} GWh** of solar energy. "
            f"SolarCast's total for the day was {abs(difference):.0f}% {direction}."
        )
        st.caption("Average error on this day")
        show_errors(errors[errors.index.date == day].mean(), MAIN_FORECASTS)
    with chart:
        lines = hourly[["actual_mw", "solarcast_mw", "official_mw"]]
        show_lines(lines.rename(columns=lambda name: name.removesuffix("_mw")), "GW")


def show_months(by_month: pd.DataFrame) -> None:
    """Monthly error in the backtest, as a share of installed capacity."""
    table = by_month.pivot(index="month", columns="forecast", values="nmae") * 100
    keys = ["solarcast", "official", "seasonal_naive", "persistence"]
    with st.expander("Results for every month"):
        st.markdown("Average error as a share of all installed solar capacity.")
        show_lines(table[["solarcast", "official", "persistence"]], "%", time_format="%b %Y")
        table = table[keys].rename(columns={key: STYLE[key][0] for key in keys})
        table.index = table.index.strftime("%B %Y").rename("Month")
        st.dataframe(table.style.format("{:.1f} %"), width="stretch", height="content")


def show_method() -> None:
    st.header("How it works", anchor=False)
    steps = {
        "1. Get the weather": "Forecasts of sun, clouds, temperature and snow for 10 places "
        "in Germany.",
        "2. Ask two models": "Decision trees (LightGBM) and a neural network (LSTM) each predict "
        "the solar power. The forecast is their average.",
        "3. Correct the level": "If the last three weeks were forecast too high or too low, the "
        "next forecast is adjusted.",
        "4. Test it fairly": "Only data from before 08:00 UTC on the previous day is used, in the "
        "tests as well as every morning.",
    }
    for column, (title, text) in zip(st.columns(4, gap="medium"), steps.items(), strict=True):
        with column:
            st.subheader(title, anchor=False)
            st.markdown(text)


def main() -> None:
    st.set_page_config(page_title="SolarCast DE", page_icon="☀️", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("SolarCast DE", anchor=False, width="stretch")
        st.link_button("Code on GitHub", REPO_URL)
    st.markdown(
        "How much solar power will Germany generate tomorrow? Two machine-learning models answer "
        "that every day from weather forecasts."
    )

    forecasts = read("forecasts.csv", ["hour_utc", "made_at"])
    metrics = read("metrics.csv", ["day"])
    by_month = read("backtest.csv", ["month"])
    backtest = read("backtest_hourly.csv", ["hour_utc"])
    if not backtest.empty:
        backtest = in_german_time(backtest)
        errors = backtest.sub(backtest["actual_mw"], axis=0).abs().drop(columns="actual_mw")
        errors.columns = errors.columns.str.removesuffix("_mw")

    if forecasts.empty:
        st.info("No forecast has been made yet.")
    else:
        show_next_forecast(forecasts, backtest)

    left, right = st.columns(2, gap="large") if not metrics.empty else (st.container(), None)
    if not backtest.empty:
        with left:
            show_score(errors, is_live=not metrics.empty)
    if not metrics.empty:
        with right:
            show_live_results(read("results.csv", ["hour_utc"]), metrics)
    if not by_month.empty:
        show_months(by_month)
    if not backtest.empty:
        show_day_explorer(backtest, errors)
    show_method()

    st.divider()
    st.caption(
        "Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de) and "
        "[Open-Meteo.com](https://open-meteo.com), both "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted and combined. "
        f"[Where the errors come from]({REPO_URL}/blob/main/notebooks/02_error_analysis.ipynb)"
    )


main()
