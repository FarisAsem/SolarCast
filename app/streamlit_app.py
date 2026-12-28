"""Dashboard: tomorrow's forecast and how good the forecasts are.

    streamlit run app/streamlit_app.py

This file is the frame around every page: menu, look and footer. The pages are
in views/, their numbers come from tables.py and their charts from ui.py. The
dashboard only reads the small files in published/. It never downloads data or
runs a model itself.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent

st.set_page_config(page_title="SolarCast DE", page_icon="☀️", layout="wide")
st.html(HERE / "style.css")
st.logo(HERE / "logo.svg", size="large")

pages = [
    st.Page("views/forecast.py", title="Forecast", default=True),
    st.Page("views/accuracy.py", title="Accuracy"),
    st.Page("views/history.py", title="History"),
    st.Page("views/method.py", title="Method"),
]
st.navigation(pages, position="top").run()

# On a phone the menu at the top is folded, so the pages are also linked here.
st.divider()
with st.container(horizontal=True):
    for page in pages:
        st.page_link(page, width="content")
st.caption(
    "Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de) and "
    "[Open-Meteo.com](https://open-meteo.com), both "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted and combined."
)
