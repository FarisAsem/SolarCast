"""Look at any day, week or month of the test year."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import ui
from tables import load, long_date, scores, with_night

LINES = ["actual", "solarcast", "official"]


def interesting_days(backtest: pd.DataFrame) -> dict[str, dt.date]:
    """Days picked by a rule, not by eye."""
    by_day = backtest.index.date
    error = (backtest["solarcast"] - backtest["actual"]).abs().groupby(by_day).mean().sort_values()
    energy = backtest["actual"].groupby(by_day).sum()
    return {
        "Typical day": error.index[len(error) // 2],
        "Biggest miss": error.index[-1],
        "Most solar power": energy.idxmax(),
        "Least solar power": energy.idxmin(),
    }


def period(day: dt.date, length: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First day of the day, week (from Monday) or month around `day`, and of the next one."""
    start = pd.Timestamp(day)
    if length == "Week":
        start -= pd.Timedelta(days=start.weekday())
        return start, start + pd.Timedelta(days=7)
    if length == "Month":
        start = start.replace(day=1)
        return start, start + pd.DateOffset(months=1)
    return start, start + pd.Timedelta(days=1)


def choose(backtest: pd.DataFrame) -> tuple[dt.date, str]:
    """The controls above the chart."""
    first, last = backtest.index[0].date(), backtest.index[-1].date()
    days = interesting_days(backtest)
    state = st.session_state
    if "day" not in state:
        state["day"] = days["Typical day"]

    def move(step: int) -> None:
        """One day, week or month back or forward, but not out of the test year."""
        start, end = period(state["day"], state["length"] or "Day")
        new = end if step > 0 else start - pd.Timedelta(days=1)
        state["day"] = min(max(new.date(), first), last)

    def jump(day: dt.date) -> None:
        state.update(day=day, length="Day")

    # Callbacks run before the page is drawn again, so they can set the date field.
    with st.container(horizontal=True, vertical_alignment="center", key="controls"):
        length = st.segmented_control(
            "Period", ["Day", "Week", "Month"], default="Day", key="length",
            label_visibility="collapsed", width="content",
        )  # fmt: skip
        with st.container(horizontal=True, width="content", gap="small"):
            st.button("", icon=":material/chevron_left:", on_click=move, args=(-1,), key="earlier")
            st.date_input(
                "Day", min_value=first, max_value=last, key="day", format="DD/MM/YYYY",
                label_visibility="collapsed", width=160,
            )  # fmt: skip
            st.button("", icon=":material/chevron_right:", on_click=move, args=(1,), key="later")
        for label, day in days.items():
            st.button(label, on_click=jump, args=(day,), type="tertiary")
    return state["day"], length or "Day"


def show_period(hours: pd.DataFrame, title: str, length: str) -> None:
    table = scores(hours)
    actual, ours = hours["actual"].sum(), hours["solarcast"].sum()
    difference = (ours / actual - 1) * 100
    direction = "too high" if difference > 0 else "too low"
    with ui.panel("period", title):
        ui.show_stats(
            [
                ("Real solar energy", f"{actual:,.0f} GWh", ""),
                ("SolarCast", f"{ours:,.0f} GWh", f"{abs(difference):.0f}% {direction}"),
                ("Highest hour", f"{hours['actual'].max():.1f} GW",
                 f"{hours['actual'].idxmax():%d %b, %H:%M}"),
                ("Average error", f"{table['mae']['solarcast']:.2f} GW",
                 f"Official forecast: {table['mae']['official']:.2f} GW"),
            ]
        )  # fmt: skip
        if length == "Day":
            ui.show_lines(hours[LINES])
        elif length == "Week":
            ui.show_lines(with_night(hours[LINES]), time_format="%a<br>%d")
        else:
            st.caption("Solar energy per day")
            by_day = hours[LINES].groupby(hours.index.normalize().tz_localize(None)).sum()
            ui.show_lines(by_day, "GWh", time_format="%d %b")
    left, right = st.columns(2, gap="small")
    with left, ui.panel("period_errors", "Average error", "Per daylight hour. Shorter is better"):
        ui.show_errors(table["mae"], list(table.index))
    with right, ui.panel("period_table", "Numbers", "All values in GW"):
        shown = hours[LINES].rename(columns={key: ui.STYLE[key][0] for key in LINES})
        shown.index = shown.index.strftime("%d %b, %H:%M").rename("Hour")
        st.dataframe(shown.style.format("{:.1f}"), width="stretch", height=260)
        ui.show_download(shown.round(3), f"solarcast_{hours.index[0]:%Y-%m-%d}_{length}.csv")


backtest = load().backtest
st.title("Look back", anchor=False)
if backtest.empty:
    st.info("There are no test results yet.")
    st.stop()
st.markdown("Compare the forecasts of the test year with what really happened.")
day, length = choose(backtest)
start, end = (time.tz_localize(backtest.index.tz) for time in period(day, length))
hours = backtest[(backtest.index >= start) & (backtest.index < end)]
if hours.empty:
    st.info("There is no data for this day.")
    st.stop()
titles = {"Day": long_date(day), "Month": f"{start:%B %Y}"}
titles["Week"] = f"{start.day} {start:%B} to {long_date(end - pd.Timedelta(days=1)).split(', ')[1]}"
show_period(hours, titles[length], length)
