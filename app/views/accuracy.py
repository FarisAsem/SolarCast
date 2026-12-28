"""How good the forecasts are: a test over one year, and every live forecast."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ui
from tables import RANGE_SHARE, Data, load, range_check, scores, without_night

DAYS_DRAWN = 7  # the live chart shows the newest days
DAYS_ENOUGH = 14  # with fewer days, the page says that they show little


def show_summary(data: Data, table: pd.DataFrame, inside: pd.Series) -> None:
    ours = table.loc["solarcast"]
    share = ""
    if not data.months.empty:
        share = f"{data.months['solarcast'].mean():.1f}% of all solar capacity"
    direction = "Too high" if ours["bias"] > 0 else "Too low"
    stats = [
        ("Average error", f"{ours['mae']:.2f} GW", share),
        ("Error reduction", f"{ours['better']:.0%}", "Compared with repeating the last full day"),
        ("Tendency", f"{ours['bias']:+.2f} GW", f"{direction} on average"),
    ]
    if len(inside):
        stats.append(
            ("Inside the likely range", f"{inside.mean():.0%}", f"Goal: {RANGE_SHARE:.0%}")
        )
    with st.container(key="panel_summary"):
        ui.show_stats(stats)


def show_comparison(table: pd.DataFrame) -> None:
    with ui.panel("bars", "Average error", "Per daylight hour. Shorter is better"):
        ui.show_errors(table["mae"], list(table.index))


def show_measures(table: pd.DataFrame) -> None:
    table = pd.DataFrame(
        {
            "MAE": table["mae"].map("{:.2f}".format),
            "RMSE": table["rmse"].map("{:.2f}".format),
            "Bias": table["bias"].map("{:+.2f}".format),
            "Skill": table["better"].map("{:.0%}".format),
        }
    )
    table.index = pd.Index([ui.STYLE[key][0] for key in table.index], name="Forecast")
    with ui.panel("measures", "All measures", "MAE, RMSE and bias in GW"):
        st.dataframe(table, width="stretch", height="content")
        st.caption(
            "MAE: average error. RMSE: the same, but big misses count more. Bias: too high (+) "
            "or too low (−) on average. Skill: how much smaller the MAE is than when repeating "
            "the last full day."
        )


def show_months(months: pd.DataFrame) -> None:
    with ui.panel("months", "Error by month", "Average error in % of all installed capacity"):
        ui.show_lines(months[ui.MAIN_FORECASTS], "%", time_format="%b", height=350)


def show_hours(backtest: pd.DataFrame) -> None:
    error = (backtest["solarcast"] - backtest["actual"]).abs()
    month = backtest.index.strftime("%Y-%m")
    table = error.groupby([month, backtest.index.hour]).mean().unstack()
    # The time zone moves the first or last hour into another month: drop such rests.
    table = table[pd.Series(month).value_counts().reindex(table.index).to_numpy() > 24]
    table.index = pd.to_datetime(table.index).strftime("%b %Y")
    with ui.panel(
        "hours", "Error by hour", "Average error of SolarCast, by time of day. Darker is worse"
    ):
        ui.show_heatmap(table, "GW")


def show_dots(backtest: pd.DataFrame) -> None:
    with ui.panel(
        "dots",
        "Forecast against reality",
        "Across: forecast. Up: reality. On the line: exactly right",
    ):
        ui.show_scatter(backtest["solarcast"], backtest["actual"])


def show_range(inside: pd.Series) -> None:
    by_month = inside.groupby(inside.index.strftime("%m")).mean()
    by_month.index = pd.to_datetime(by_month.index, format="%m").strftime("%b")
    with ui.panel(
        "range", "Can you trust the likely range?", "How often the real value was inside it"
    ):
        ui.show_shares(by_month, RANGE_SHARE)
        st.caption(
            f"The range is least reliable in {by_month.idxmin()} ({by_month.min():.0%}). For "
            "this test, the range of each month comes from the errors of the other months."
        )


def show_live(data: Data) -> None:
    """The forecasts that were really made before the day began."""
    metrics, n_days = data.metrics, len(data.metrics)
    st.header("Live forecasts", anchor=False)
    st.markdown(
        f"Every forecast is saved when it is made and never changed. Days scored so far: "
        f"**{n_days}**." + (" Too early to judge." if n_days < DAYS_ENOUGH else "")
    )
    left, right = st.columns(2, gap="small")
    with left, ui.panel("live_bars", "Average error", "Over all scored days"):
        ui.show_errors(metrics.mean(), ui.MAIN_FORECASTS)
    drawn = metrics.index[-DAYS_DRAWN:]
    days = data.results.index.tz_convert("UTC").tz_localize(None).normalize()
    lines = data.results.loc[days.isin(drawn), ["actual", "solarcast", "official"]]
    title = f"{drawn[0]:%d %B}" + (f" to {drawn[-1]:%d %B}" if len(drawn) > 1 else "")
    with right, ui.panel("live_lines", "Forecast and reality", title):
        ui.show_lines(without_night(lines) if len(drawn) == 1 else lines, time_format=(
            "%H:%M" if len(drawn) == 1 else "%a<br>%d"), height=250)  # fmt: skip
    show_log(data)


def show_log(data: Data) -> None:
    """One row per forecast, the newest first."""
    utc_day = data.forecasts.index.tz_convert("UTC").tz_localize(None).normalize()
    log = data.forecasts.groupby(utc_day).agg(
        made_at=("made_at", "first"), late=("late", "any"), energy=("solarcast", "sum")
    )
    if not data.results.empty:
        result_day = data.results.index.tz_convert("UTC").tz_localize(None).normalize()
        log["actual"] = data.results["actual"].groupby(result_day).sum()
    log["error"] = data.metrics["solarcast"]
    log.loc[log["error"].isna(), "actual"] = None  # that day isn't complete yet
    table = pd.DataFrame(
        {
            "Made (UTC)": log["made_at"].dt.strftime("%d %b, %H:%M"),
            "On time": log["late"].map({True: "No", False: "Yes"}),
            "Forecast": [f"{value:.0f} GWh" for value in log["energy"]],
            "Reality": [f"{value:.0f} GWh" if value > 0 else "Open" for value in log["actual"]],
            "Average error": [f"{value:.2f} GW" if value > 0 else "Open" for value in log["error"]],
        },
        index=log.index,
    ).iloc[::-1]
    table.index = table.index.strftime("%d %b %Y").rename("Day")
    with ui.panel("log", "All forecasts so far"):
        st.dataframe(table, width="stretch", height="content" if len(table) < 12 else 420)
        ui.show_download(table, "solarcast_log.csv")


data = load()
st.title("How good is SolarCast?", anchor=False)
if data.backtest.empty:
    st.info("There are no test results yet.")
else:
    first, last = data.backtest.index[0], data.backtest.index[-1]
    st.markdown(
        f"Test over one year, {first:%B %Y} to {last:%B %Y}. Every month was forecast by models "
        "that had only seen earlier data."
    )
    table, inside = scores(data.backtest), range_check(data.backtest)
    show_summary(data, table, inside)
    left, right = st.columns(2, gap="small")
    with left:
        show_comparison(table)
    with right:
        show_measures(table)
    if not data.months.empty:
        left, right = st.columns(2, gap="small")
        with left:
            show_months(data.months)
        with right:
            show_hours(data.backtest)
    if len(inside):
        left, right = st.columns(2, gap="small")
        with left:
            show_dots(data.backtest)
        with right:
            show_range(inside)
if not data.metrics.empty:
    show_live(data)
