"""ActSense AI — Real-Time Human Activity Recognition Application Entry Point."""

from __future__ import annotations

import streamlit as st

from frontend.dashboard import run_dashboard
from utils.config import ensure_directories

st.set_page_config(
    page_title="ActSense AI | Human Activity Recognition",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()
run_dashboard()
