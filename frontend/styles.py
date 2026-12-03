"""Modern dark-theme CSS styling for the ActSense AI Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

DARK_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #0B0F19;
    --bg-secondary: #111827;
    --bg-card: #151D2E;
    --border-subtle: #1F2A3D;
    --text-primary: #F1F5F9;
    --text-muted: #94A3B8;
    --accent-blue: #3B82F6;
    --accent-indigo: #6366F1;
    --accent-violet: #8B5CF6;
    --status-green: #10B981;
    --status-amber: #F59E0B;
    --status-red: #EF4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary);
    border-right: 1px solid var(--border-subtle);
}

/* Header bar */
.actsense-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
    background: linear-gradient(135deg, #111827 0%, #151D2E 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
}

.actsense-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.actsense-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #3B82F6 0%, #8B5CF6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 1rem;
    color: #FFFFFF;
    letter-spacing: 0.02em;
}

.actsense-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.2;
}

.actsense-subtitle {
    font-size: 0.84rem;
    color: var(--text-muted);
    margin: 0.1rem 0 0 0;
}

.status-pill-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.32rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid var(--border-subtle);
    background-color: #0F172A;
    color: #CBD5E1;
}

.pill-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

.dot-green { background-color: #10B981; }
.dot-amber { background-color: #F59E0B; }
.dot-blue { background-color: #3B82F6; }
.dot-slate { background-color: #64748B; }
.dot-red { background-color: #EF4444; }

/* KPI cards */
.kpi-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    transition: border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: #334155;
}

.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F8FAFC;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}

.kpi-sub {
    font-size: 0.76rem;
    color: #94A3B8;
    margin-top: 0.3rem;
}

/* Main section cards */
.panel-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}

.panel-heading {
    font-size: 0.92rem;
    font-weight: 600;
    color: #E2E8F0;
    margin-bottom: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.activity-hero {
    font-size: 2.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    line-height: 1.15;
    margin: 0.2rem 0 0.45rem 0;
}

.confidence-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background-color: #0F172A;
    border: 1px solid #1E293B;
    overflow: hidden;
    margin: 0.45rem 0 0.75rem 0;
}

.confidence-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
    transition: width 0.2s ease;
}

.recent-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0.65rem;
    border-radius: 8px;
    background-color: #0F172A;
    border: 1px solid #1E293B;
    margin-bottom: 0.45rem;
    font-size: 0.82rem;
}

/* Tighten Streamlit buttons */
div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid #2A3852;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #3B82F6 0%, #6366F1 100%);
    border: none;
    color: #FFFFFF;
}
</style>
"""


def inject_styles() -> None:
    """Inject custom dark theme CSS into the Streamlit page."""
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
