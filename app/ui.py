"""Charts and other building blocks that the pages share."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_URL = "https://github.com/FarisAsem/SolarCast"

# Every line and bar keeps its name and color on all pages. The colors were
# checked: color-blind people can tell them apart too.
STYLE = {
    "actual": ("What really happened", "#14202e"),
    "solarcast": ("SolarCast", "#e8710a"),
    "official": ("Official forecast", "#2a6fd6"),
    "seasonal_naive": ("Average of the last 7 days", "#a3adba"),
    "persistence": ("Same as the last full day", "#a3adba"),
    "lgbm": ("Decision trees (LightGBM)", "#6b4fc4"),
    "lstm": ("Neural network (LSTM)", "#008a78"),
}
MAIN_FORECASTS = ["solarcast", "official", "persistence"]
INK, GRID, MUTED = "#14202e", "#e3e8ee", "#536274"
SUN, SKY_GRID, SKY_TEXT = "#f2a01e", "rgba(255,255,255,0.12)", "#b4c3d6"  # on the dark panel
SEQUENTIAL = ["#fff4e8", "#fbd3a8", "#f4a65a", "#e8710a", "#a94a00", "#6b2e00"]  # little to much
ONE_DAY = 24 * 60 * 60 * 1000  # plotly counts time in milliseconds


# --- text blocks -----------------------------------------------------------------


@contextmanager
def panel(name: str, title: str, text: str = "") -> Iterator[None]:
    """White box with a title. style.css finds it by its key."""
    with st.container(key=f"panel_{name}", height="stretch"):
        st.subheader(title, anchor=False)
        if text:
            st.caption(text)
        yield


def show_stats(stats: list[tuple[str, str, str]]) -> None:
    """Key figures next to each other: (label, value, note)."""
    cells = "".join(
        f'<div><div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="note">{note}</div></div>'
        for label, value, note in stats
    )
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def show_errors(errors: pd.Series, keys: list[str]) -> None:
    """One bar per forecast with its average error, the best one first."""
    errors = errors[keys].sort_values()
    rows = "".join(
        f'<div><div class="row"><span>{STYLE[key][0]}</span>'
        f'<span class="value">{error:.2f} GW</span></div>'
        f'<div class="bar" style="width:{error / errors.max():.1%};'
        f'background:{STYLE[key][1]}"></div></div>'
        for key, error in errors.items()
    )
    st.markdown(f'<div class="errors">{rows}</div>', unsafe_allow_html=True)


def show_download(table: pd.DataFrame, file_name: str) -> None:
    st.download_button(
        "Download as CSV",
        table.to_csv().encode(),
        file_name,
        "text/csv",
        icon=":material/download:",
    )


# --- charts ------------------------------------------------------------------------


def show_chart(figure: go.Figure, height: int, grid: str = GRID, text: str = MUTED) -> None:
    """Shared look. Zooming is off, so that scrolling works on a phone."""
    font = {"family": "IBM Plex Sans, sans-serif", "size": 13, "color": text}
    figure.update_layout(
        height=height,
        font=font,
        hoverlabel={"font": font | {"color": INK}, "bgcolor": "#ffffff", "bordercolor": GRID},
        margin={"l": 0, "r": 8, "t": 10, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "x": 0, "font": font},
    )
    # Invisible ticks keep some space between the labels and the lines.
    ticks = {"ticks": "outside", "ticklen": 8, "tickcolor": "rgba(0,0,0,0)", "automargin": True}
    figure.update_xaxes(gridcolor=grid, zeroline=False, tickangle=0, **ticks)
    figure.update_yaxes(gridcolor=grid, zeroline=False, **ticks)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def show_lines(
    lines: pd.DataFrame, unit: str = "GW", time_format: str = "%H:%M", height: int = 330
) -> None:
    """Line chart with one line per column. The columns are keys of STYLE."""
    figure = go.Figure()
    for key, series in lines.items():
        name, color = STYLE[key]
        figure.add_scatter(
            x=series.index,
            y=series,
            name=name,
            mode="lines",
            line={"color": color, "width": 2.2},
            hovertemplate=f"%{{y:.1f}} {unit}",
        )
    figure.update_layout(hovermode="x unified")
    figure.update_yaxes(ticksuffix=f" {unit}", nticks=6, rangemode="tozero")
    figure.update_xaxes(tickformat=time_format, nticks=6, showgrid=False)
    if len(lines) > 24 and lines.index[-1] - lines.index[0] < pd.Timedelta(days=8):
        figure.update_xaxes(dtick=ONE_DAY)  # several days: one label per day
    show_chart(figure, height)


def show_forecast(power: pd.Series, bounds: pd.DataFrame | None, last_year: pd.Series) -> None:
    """The forecast on the dark panel, with its likely range and its highest hour."""
    figure = go.Figure()
    if bounds is not None:
        text = [f"{low:.1f} to {high:.1f} GW" for low, high in bounds.to_numpy()]
        line = {"width": 0}
        figure.add_scatter(
            x=bounds.index, y=bounds["low"], mode="lines", line=line, showlegend=False,
            hoverinfo="skip",
        )  # fmt: skip
        figure.add_scatter(
            x=bounds.index, y=bounds["high"], mode="lines", line=line, name="Likely range",
            fill="tonexty", fillcolor="rgba(242,160,30,0.24)", customdata=text,
            hovertemplate="%{customdata}",
        )  # fmt: skip
    if last_year.sum() > 0:
        figure.add_scatter(
            x=last_year.index, y=last_year, name="Average day at this time last year",
            mode="lines", line={"color": "#9fb1c9", "width": 1.8, "dash": "dot"},
            hovertemplate="%{y:.1f} GW",
        )  # fmt: skip
    figure.add_scatter(
        x=power.index, y=power, name="Forecast", mode="lines",
        line={"color": SUN, "width": 3.2}, hovertemplate="%{y:.1f} GW",
    )  # fmt: skip
    figure.add_scatter(
        x=[power.idxmax()], y=[power.max()], mode="markers", showlegend=False, hoverinfo="skip",
        marker={"color": SUN, "size": 12, "line": {"color": "#12243a", "width": 2}},
    )  # fmt: skip
    figure.update_layout(hovermode="x unified", legend={"traceorder": "reversed"})
    figure.update_yaxes(ticksuffix=" GW", nticks=6, rangemode="tozero")
    figure.update_xaxes(tickformat="%H:%M", nticks=7, showgrid=False)
    show_chart(figure, height=350, grid=SKY_GRID, text=SKY_TEXT)


def show_map(places: pd.DataFrame) -> None:
    """Germany with the sunshine per place. `places` has lat, lon and sun (kWh/m²)."""
    outline = pd.read_csv(Path(__file__).with_name("germany.csv"))
    figure = go.Figure()
    for _, part in outline.groupby("part"):  # mainland and islands
        figure.add_scatter(
            x=part["lon"], y=part["lat"], mode="lines", fill="toself", fillcolor="#eef2f6",
            line={"color": "#b9c4d1", "width": 1}, hoverinfo="skip",
        )  # fmt: skip
    # Labels go to the right, except where they would hit something there.
    sides = {"augsburg": "middle left", "stuttgart": "middle left", "cottbus": "top center"}
    figure.add_scatter(
        x=places["lon"],
        y=places["lat"],
        mode="markers+text",
        marker={
            "size": 17,
            "color": places["sun"],
            "colorscale": SEQUENTIAL[1:],
            "cmin": 0,
            "cmax": max(places["sun"].max(), 1),
            "line": {"color": "#ffffff", "width": 1.5},
        },
        text=[f"{name.title()} <b>{sun:.1f}</b>" for name, sun in places["sun"].items()],
        textposition=[sides.get(name, "middle right") for name in places.index],
        textfont={"size": 12, "color": INK},
        customdata=places[["cloud_cover", "temperature_2m"]],
        hovertemplate="%{text} kWh/m²<br>Clouds %{customdata[0]:.0f}%<br>"
        "Up to %{customdata[1]:.0f} °C<extra></extra>",
    )
    figure.update_layout(showlegend=False)
    figure.update_xaxes(visible=False, range=[5.2, 16.0])
    # One degree of latitude is about 1.6 times as long as one of longitude here.
    figure.update_yaxes(visible=False, range=[47.1, 55.2], scaleanchor="x", scaleratio=1.6)
    show_chart(figure, height=390)


def show_heatmap(table: pd.DataFrame, unit: str) -> None:
    """Colored grid, darker = more. Empty cells are night."""
    figure = go.Figure(
        go.Heatmap(
            x=table.columns,
            y=table.index,
            z=table,
            colorscale=SEQUENTIAL,
            zmin=0,
            xgap=2,
            ygap=2,
            hovertemplate=f"%{{y}}, %{{x}}:00: %{{z:.1f}} {unit}<extra></extra>",
            colorbar={"thickness": 10, "ticksuffix": f" {unit}", "outlinewidth": 0, "nticks": 5},
        )
    )
    figure.update_xaxes(showgrid=False, dtick=2)
    figure.update_yaxes(showgrid=False, autorange="reversed")
    show_chart(figure, height=350)


def show_scatter(forecast: pd.Series, actual: pd.Series) -> None:
    """Forecast against reality, one dot per hour. A perfect forecast is on the line."""
    top = max(forecast.max(), actual.max())
    figure = go.Figure()
    figure.add_scatter(
        x=forecast, y=actual, mode="markers",
        marker={"color": STYLE["solarcast"][1], "size": 4, "opacity": 0.3},
        text=[f"{hour.day} {hour:%B %Y, %H:%M}" for hour in forecast.index],
        hovertemplate="%{text}<br>Forecast %{x:.1f} GW<br>Real %{y:.1f} GW<extra></extra>",
    )  # fmt: skip
    figure.add_scatter(
        x=[0, top], y=[0, top], mode="lines", hoverinfo="skip",
        line={"color": INK, "width": 1.5, "dash": "dash"},
    )  # fmt: skip
    figure.update_layout(showlegend=False)
    figure.update_xaxes(ticksuffix=" GW", nticks=6, range=[-1, top * 1.03])
    figure.update_yaxes(ticksuffix=" GW", nticks=6, range=[-1, top * 1.03])
    show_chart(figure, height=350)


def show_shares(shares: pd.Series, target: float) -> None:
    """One column per month with a share between 0 and 1, and a line for the target."""
    figure = go.Figure(
        go.Bar(
            x=shares.index,
            y=shares,
            marker={"color": STYLE["solarcast"][1], "cornerradius": 4},
            hovertemplate="%{x}: %{y:.0%}<extra></extra>",
        )
    )
    figure.add_hline(
        y=target, line={"color": MUTED, "width": 1.5, "dash": "dash"},
        annotation={"text": f"Goal {target:.0%}", "font": {"color": MUTED}},
        annotation_position="top left",
    )  # fmt: skip
    figure.update_layout(bargap=0.45)
    figure.update_xaxes(showgrid=False, tickfont={"size": 11})
    figure.update_yaxes(tickformat=".0%", range=[0, 1.05], nticks=6)
    show_chart(figure, height=300)
