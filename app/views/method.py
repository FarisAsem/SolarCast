"""How the forecast is made, where the data comes from and what the limits are."""

from __future__ import annotations

import streamlit as st

import ui

STEPS = {
    "1. Get the weather": "Forecasts of sun, clouds, temperature and snow for 10 places in "
    "Germany: the newest one and an older one.",
    "2. Ask two models": "Decision trees (LightGBM) and a neural network (LSTM) each predict the "
    "solar power. The forecast is their average.",
    "3. Correct the level": "If the last three weeks were forecast too high or too low, the next "
    "forecast is adjusted.",
    "4. Test it fairly": "Only data from before 08:00 UTC on the previous day is used, in the "
    "tests as well as every morning.",
}
SOURCES = """
| Data | Source | Used for |
|---|---|---|
| Solar power per hour | [SMARD.de](https://www.smard.de) | Training and checking |
| Installed solar capacity | [SMARD.de](https://www.smard.de) | Growth over time |
| Official forecast | [SMARD.de](https://www.smard.de) | Comparison only |
| Weather forecasts | [Open-Meteo.com](https://open-meteo.com) | Input of the models |
"""
LIMITS = """
- **Snow:** it can cover the panels, and the models can't see that directly. In January 2026
  the forecast was often too high.
- **Ten places for all of Germany:** a small cloud field between them is missed.
- **Real values come later:** the last full day a forecast can use is two days before the
  day it is for.
- **The official forecast is better.** It comes out about 10 hours later.
"""
WORDS = """
- **GW (gigawatt):** power at one moment. 1 GW is about one large power plant.
- **GWh (gigawatt hour):** energy. 1 GW for one hour.
- **Capacity:** what all solar panels together could deliver in perfect conditions.
- **Likely range:** should hold the real value 8 out of 10 times. It comes from the errors of
  past forecasts that were about as high.
"""

st.title("How it works", anchor=False)
for column, (title, text) in zip(st.columns(4, gap="small"), STEPS.items(), strict=True):
    with column, ui.panel(f"step_{title[0]}", title):
        st.markdown(text)
with ui.panel("sources", "Where the data comes from"):
    st.markdown(SOURCES)
left, right = st.columns(2, gap="small")
with left, ui.panel("limits", "What it can't do"):
    st.markdown(LIMITS)
with right, ui.panel("words", "Words used here"):
    st.markdown(WORDS)
with st.container(horizontal=True):
    st.link_button("Code on GitHub", ui.REPO_URL, icon=":material/code:")
    st.link_button(
        "Where the errors come from",
        f"{ui.REPO_URL}/blob/main/notebooks/02_error_analysis.ipynb",
        icon=":material/monitoring:",
    )
