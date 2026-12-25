"""Draw the README chart: actual generation and forecasts in a typical week.

"Typical" is chosen by a rule, not by eye: of all full weeks in the test
year, the one whose LightGBM error is the median. Run after the backfill:

    python scripts/readme_chart.py
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from solarcast import storage
from solarcast.config import REPO_ROOT
from solarcast.models.lgbm import backtest

OUTPUT = REPO_ROOT / "Docs" / "images" / "typical_week.png"
LINES = {
    "actual_mw": ("Actual", "#191919"),
    "lgbm_mw": ("LightGBM (this project)", "#257de0"),
    "official_mw": ("Official forecast", "#f47230"),
}
MUTED = "#666666"


def typical_week(frame: pd.DataFrame) -> pd.DataFrame:
    """The full Monday-Sunday week with the median LightGBM error."""
    error = (frame["lgbm_mw"] - frame["actual_mw"]).abs()
    monday = frame.index.floor("D") - pd.to_timedelta(frame.index.day_of_week, unit="D")
    weeks = error.groupby(monday).agg(["mean", "size"])
    ranked = weeks[weeks["size"] == 7 * 24].sort_values("mean")
    return frame[monday == ranked.index[len(ranked) // 2]]


def draw(week: pd.DataFrame) -> None:
    """Save the line chart for one week, in GW."""
    start, end = week.index[0], week.index[-1]
    fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
    for column, (label, color) in LINES.items():
        ax.plot(week.index, week[column] / 1000, color=color, label=label, linewidth=2)
    ax.set_title(
        f"German solar generation, {start.day} {start:%B} to {end.day} {end:%B %Y} (GW, UTC)",
        loc="left",
        color="#191919",
    )
    ax.set_xlim(start, end)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, frameon=False, labelcolor=MUTED
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    con = storage.connect(read_only=True)
    draw(typical_week(backtest(con)))
    con.close()
    print(f"Saved {OUTPUT.relative_to(REPO_ROOT)}")
