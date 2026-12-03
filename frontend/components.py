"""Reusable UI cards, telemetry panels, and Plotly charts for ActSense AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from machine_learning.predict import PredictionResult
from services.analytics_service import ActivitySegment, SessionAnalytics
from utils.config import (
    ACTIVITIES,
    ACTIVITY_COLORS,
    STATUS_BUFFERING,
    STATUS_LOW_VISIBILITY,
    STATUS_MODEL_NOT_TRAINED,
    STATUS_NO_PERSON,
    STATUS_PREDICTED,
    STATUS_UNCERTAIN,
)
from utils.helpers import format_duration


def _plotly_dark_layout(fig: go.Figure, title: str = "", height: int = 310) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E2E8F0"), x=0.0, xanchor="left"),
        height=height,
        margin=dict(l=16, r=16, t=42 if title else 18, b=18),
        paper_bgcolor="rgba(21, 29, 46, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1")),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    return fig


def render_header(
    model_trained: bool,
    camera_active: bool,
    body_visible: bool,
) -> None:
    """Render top ActSense AI branding and live system status indicators."""
    cam_dot = "dot-green" if camera_active else "dot-slate"
    cam_text = "Camera Active" if camera_active else "Camera Standby"

    model_dot = "dot-blue" if model_trained else "dot-amber"
    model_text = "Classifier Ready" if model_trained else "Model Untrained"

    pose_dot = "dot-green" if body_visible else "dot-slate"
    pose_text = "Body Visible" if body_visible else "Awaiting Pose"

    html = f"""
    <div class="actsense-header">
        <div class="actsense-brand">
            <div class="actsense-logo">AS</div>
            <div>
                <div class="actsense-title">ActSense AI</div>
                <div class="actsense-subtitle">Real-Time Human Activity Recognition &amp; Pose Analytics</div>
            </div>
        </div>
        <div class="status-pill-group">
            <span class="status-pill"><span class="pill-dot {cam_dot}"></span>{cam_text}</span>
            <span class="status-pill"><span class="pill-dot {model_dot}"></span>{model_text}</span>
            <span class="status-pill"><span class="pill-dot {pose_dot}"></span>{pose_text}</span>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_cards(
    prediction: PredictionResult,
    fps: float,
    total_detected_frames: int,
) -> None:
    """Render the 4 top KPI summary cards."""
    col1, col2, col3, col4 = st.columns(4)

    act_display = prediction.activity
    conf_display = f"{prediction.confidence * 100:.1f}%" if prediction.status == STATUS_PREDICTED else "—"
    fps_display = f"{fps:.1f}" if fps > 0 else "0.0"

    status_sub_map = {
        STATUS_PREDICTED: "Confirmed prediction",
        STATUS_UNCERTAIN: "Below confidence threshold",
        STATUS_BUFFERING: f"{prediction.frames_collected}/{prediction.frames_required} frames buffered",
        STATUS_LOW_VISIBILITY: "Partial / occluded body",
        STATUS_NO_PERSON: "No person in view",
        STATUS_MODEL_NOT_TRAINED: "Train classifier first",
    }
    sub_text = status_sub_map.get(prediction.status, prediction.reason or "Ready")

    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Current Activity</div>
                <div class="kpi-value">{act_display}</div>
                <div class="kpi-sub">{sub_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Prediction Confidence</div>
                <div class="kpi-value">{conf_display}</div>
                <div class="kpi-sub">Smoothed temporal score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Measured FPS</div>
                <div class="kpi-value">{fps_display}</div>
                <div class="kpi-sub">Real-time CV + ML rate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Detected Pose Frames</div>
                <div class="kpi-value">{total_detected_frames:,}</div>
                <div class="kpi-sub">Frames with valid tracking</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction_panel(
    prediction: PredictionResult,
    visibility_ok: bool,
    visibility_reason: str,
    recent_segments: List[ActivitySegment],
) -> None:
    """Render the right-side live activity prediction card, confidence meter, and recent activity."""
    accent = ACTIVITY_COLORS.get(prediction.activity, "#3B82F6")
    conf_pct = max(0.0, min(100.0, prediction.confidence * 100.0))
    vis_badge_color = "#10B981" if visibility_ok else "#F59E0B"

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-heading">
                <span>Live Classification</span>
                <span style="font-size:0.76rem; color:{vis_badge_color}; font-weight:600;">
                    {visibility_reason}
                </span>
            </div>
            <div class="activity-hero" style="color:{accent if prediction.status == STATUS_PREDICTED else '#E2E8F0'};">
                {prediction.activity}
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#94A3B8;">
                <span>Status: <strong style="color:#E2E8F0;">{prediction.status}</strong></span>
                <span>Confidence: <strong style="color:#F8FAFC;">{conf_pct:.1f}%</strong></span>
            </div>
            <div class="confidence-track">
                <div class="confidence-fill" style="width:{conf_pct:.1f}%;"></div>
            </div>
            <div style="font-size:0.78rem; color:#94A3B8;">
                {prediction.reason or 'Waiting for camera frames...'}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if prediction.probabilities:
        st.markdown('<div class="panel-card"><div class="panel-heading">Class Probabilities</div>', unsafe_allow_html=True)
        for cls_name in ACTIVITIES:
            prob = prediction.probabilities.get(cls_name, 0.0)
            st.progress(min(1.0, max(0.0, float(prob))), text=f"{cls_name}: {prob * 100:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card"><div class="panel-heading">Recent Activity Episodes</div>', unsafe_allow_html=True)
    if not recent_segments:
        st.caption("No confirmed activity episodes recorded in this session yet.")
    else:
        for seg in recent_segments[:5]:
            color = ACTIVITY_COLORS.get(seg.activity, "#3B82F6")
            dur_str = format_duration(seg.duration_seconds) if seg.duration_seconds >= 1 else f"{seg.frame_count} frames"
            st.markdown(
                f"""
                <div class="recent-item">
                    <span><strong style="color:{color};">{seg.activity}</strong> (P{seg.person_id})</span>
                    <span style="color:#94A3B8;">{dur_str} &middot; {seg.avg_confidence * 100:.0f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def render_analytics_charts(analytics: SessionAnalytics) -> None:
    """Render genuine analytics charts and session summary from live SessionAnalytics."""
    summary = analytics.get_summary()
    events_df = analytics.get_events_dataframe()
    segments_df = analytics.get_segments_dataframe()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Session Duration", format_duration(summary["session_duration_seconds"]))
    s2.metric("Active Detection Time", format_duration(summary["total_detection_duration_seconds"]))
    s3.metric("Activity Transitions", str(summary["activity_transitions"]))
    s4.metric(
        "Avg Confidence",
        f"{summary['average_confidence'] * 100:.1f}%" if summary["total_predictions"] > 0 else "—",
    )

    if events_df.empty:
        st.info(
            "No genuine activity predictions have been recorded in this session yet. "
            "Start the camera with a trained classifier to populate live analytics charts."
        )
        return

    col_a, col_b = st.columns(2)

    # 1. Activity Distribution Chart (frame counts & durations)
    with col_a:
        dist_rows = [
            {
                "Activity": act,
                "Detections": summary["frame_counts"].get(act, 0),
                "Duration (s)": round(summary["activity_durations"].get(act, 0.0), 2),
            }
            for act in ACTIVITIES
            if summary["frame_counts"].get(act, 0) > 0
        ]
        dist_df = pd.DataFrame(dist_rows)
        fig_dist = px.pie(
            dist_df,
            names="Activity",
            values="Detections",
            hole=0.52,
            color="Activity",
            color_discrete_map=ACTIVITY_COLORS,
        )
        fig_dist.update_traces(textinfo="percent+label")
        _plotly_dark_layout(fig_dist, "Activity Distribution")
        st.plotly_chart(fig_dist, width="stretch")

    # 2. Total Detections & Duration per Activity
    with col_b:
        bar_rows = [
            {
                "Activity": act,
                "Duration (s)": round(summary["activity_durations"].get(act, 0.0), 2),
                "Detections": summary["frame_counts"].get(act, 0),
            }
            for act in ACTIVITIES
        ]
        bar_df = pd.DataFrame(bar_rows)
        fig_dur = px.bar(
            bar_df,
            x="Activity",
            y="Duration (s)",
            text="Detections",
            color="Activity",
            color_discrete_map=ACTIVITY_COLORS,
        )
        fig_dur.update_traces(textposition="outside")
        fig_dur.update_layout(showlegend=False)
        _plotly_dark_layout(fig_dur, "Activity Duration (s) & Total Detections")
        st.plotly_chart(fig_dur, width="stretch")

    col_c, col_d = st.columns(2)

    # 3. Activity Detection Timeline
    with col_c:
        fig_timeline = px.scatter(
            events_df,
            x="datetime",
            y="activity",
            color="activity",
            color_discrete_map=ACTIVITY_COLORS,
            hover_data=["confidence", "person_id"],
        )
        fig_timeline.update_traces(marker=dict(size=8))
        fig_timeline.update_layout(showlegend=False, xaxis_title="Time (UTC)", yaxis_title="Activity")
        _plotly_dark_layout(fig_timeline, "Activity Detection Timeline")
        st.plotly_chart(fig_timeline, width="stretch")

    # 4. Confidence Over Time
    with col_d:
        fig_conf = px.line(
            events_df,
            x="datetime",
            y="confidence",
            color="activity",
            color_discrete_map=ACTIVITY_COLORS,
            markers=True,
        )
        fig_conf.update_yaxes(range=[0.0, 1.05], tickformat=".0%")
        fig_conf.update_layout(xaxis_title="Time (UTC)", yaxis_title="Confidence")
        _plotly_dark_layout(fig_conf, "Prediction Confidence Over Time")
        st.plotly_chart(fig_conf, width="stretch")

    if not segments_df.empty:
        st.markdown("##### Activity Duration Statistics")
        st.dataframe(segments_df.tail(25), width="stretch", hide_index=True)
