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
GRID, INK, MUTED = "#e7e7e7", "#191919", "#666666"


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
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        dragmode=False,
        legend={"orientation": "h", "y": -0.15, "x": 0},
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def show_lines(lines: dict[str, pd.Series], unit: str) -> None:
    """Line chart with one line per entry of STYLE used as a key in `lines`."""
    figure = go.Figure()
    for key, series in lines.items():
        name, color = STYLE[key]
        figure.add_scatter(
            x=series.index,
            y=series,
            name=name,
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate=f"%{{y:.1f}} {unit}",
        )
    figure.update_layout(
        hovermode="x unified",
        showlegend=len(lines) > 1,
        yaxis={"rangemode": "tozero", "gridcolor": GRID, "title": unit, "color": MUTED},
        xaxis={"showgrid": False, "color": MUTED},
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
            text=[f"{values[key]:,.0f} MW" for key in keys],
            textposition="outside",
            textfont={"color": INK, "size": 14},
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        bargap=0.4,
        xaxis={"visible": False, "range": [0, max(values.values()) * 1.6]},
        yaxis={"color": INK, "tickfont": {"size": 14}},
    )
    show_chart(figure, height=200)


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


def show_next_forecast(forecasts: pd.DataFrame, backtest: pd.DataFrame) -> None:
    """The newest forecast as key figures and a chart."""
    newest = in_german_time(forecasts[forecasts["made_at"] == forecasts["made_at"].max()])
    power = newest["solarcast_mw"] / 1000
    made_at = newest["made_at"].iloc[0].tz_convert(BERLIN)
    day = power.index[12].date()
    last_year = same_time_last_year(backtest, day)

    st.header(f"Forecast for {long_date(day)}")
    peak, energy, comparison = st.columns(3)
    peak.metric("Highest hour", f"{power.max():.1f} GW")
    peak.caption(f"from {power.idxmax():%H:%M} German time")
    energy.metric("Whole day", f"{power.sum():.0f} GWh")
    energy.caption("solar energy")
    lines = {"solarcast": power}
    if last_year.sum() > 0:
        comparison.metric("Against last year", f"{power.sum() / last_year.sum() - 1:+.0%}")
        comparison.caption("compared with an average day at this time last year")
        lines["last_year"] = pd.Series(last_year[power.index.hour].to_numpy(), power.index)

    show_lines(lines, "GW")
    late = " It was made later than planned (after 08:00 UTC)." if newest["late"].any() else ""
    st.caption(f"Made on {made_at.day} {made_at:%B} at {made_at:%H:%M} German time.{late}")


def show_live_results(results: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Forecasts of the last days against what really happened."""
    first_day = metrics["day"].max() - pd.Timedelta(days=DAYS_SHOWN - 1)
    recent = metrics[metrics["day"] >= first_day]
    average = recent.groupby("forecast")["mae_mw"].mean()
    n_days = recent["day"].nunique()

    st.header("The last forecasts")
    columns = st.columns(3)
    for column, key in zip(columns, ["solarcast", "official", "persistence"]):
        column.metric(STYLE[key][0], f"{average[key]:,.0f} MW")
    st.caption(
        f"Average error per daylight hour over {n_days} day{'s' if n_days > 1 else ''}. "
        "Lower is better."
    )
    hourly = results[results["hour_utc"].dt.tz_localize(None) >= first_day]
    hourly = in_german_time(hourly) / 1000
    show_lines({key: hourly[f"{key}_mw"] for key in ["actual", "solarcast", "official"]}, "GW")


def show_score(errors: pd.DataFrame, is_live: bool) -> None:
    """The main result of the backtest. `errors` holds one row per daylight hour."""
    average = errors.mean()
    st.header("How good is it?")
    st.markdown(
        f"SolarCast's average error is **{1 - average['solarcast'] / average['persistence']:.0%} "
        "smaller** than if you simply expect the same as on the last full day. The official "
        "forecast of the grid operators is still better. It is published about 10 hours after "
        "SolarCast's planned forecast time, so it can use newer weather data."
    )
    show_bars(average.to_dict())
    first, last = errors.index[0], errors.index[-1]
    st.caption(
        f"Average error per daylight hour, {first:%B %Y} to {last:%B %Y}. This is a backtest: "
        "every month was forecast by a model that had only seen earlier data."
        + ("" if is_live else " The scores of the live forecasts will appear on this page too.")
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
    st.write("Compare the forecasts with what really happened, on any day of the backtest.")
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
    for column, key in zip(st.columns(3), ["solarcast", "official", "persistence"]):
        column.metric(STYLE[key][0], f"{error[key]:,.0f} MW")
    st.caption("Average error per daylight hour on this day. Lower is better.")


def show_months(by_month: pd.DataFrame) -> None:
    """Monthly error in the backtest, as a share of installed capacity."""
    st.header("Month by month")
    st.write("Average error as a share of all installed solar capacity. Lower is better.")
    table = by_month.pivot(index="month", columns="forecast", values="nmae") * 100
    show_lines({key: table[key] for key in ["solarcast", "official", "persistence"]}, "%")
    with st.expander("Show as a table"):
        keys = ["solarcast", "official", "seasonal_naive", "persistence"]
        table = table[keys].rename(columns={key: STYLE[key][0] for key in keys})
        table.index = table.index.strftime("%B %Y").rename("Month")
        st.dataframe(table.style.format("{:.1f} %"), width="stretch")


def show_method() -> None:
    st.header("How it works")
    st.markdown(
        "1. **Weather:** forecasts of sunshine, clouds, temperature and snow for 10 places in "
        "Germany.\n"
        "2. **Two models:** LightGBM (decision trees) and an LSTM (a neural network) turn them "
        "into solar power. Their results are averaged.\n"
        "3. **Correction:** if the forecasts of the last three weeks were too high or too low, "
        "the next one is adjusted.\n"
        "4. **No looking ahead:** every forecast in the backtest only uses data from before "
        "08:00 UTC on the previous day.\n\n"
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
        show_day_explorer(backtest, errors)
    if not by_month.empty:
        show_months(by_month)
    show_method()

    st.divider()
    st.caption(
        "Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de) and "
        "[Open-Meteo.com](https://open-meteo.com), both "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted and combined."
    )


main()
