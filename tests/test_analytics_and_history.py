"""Tests for session-based activity history, segment tracking, transitions, and CSV export."""

from __future__ import annotations

from machine_learning.predict import PredictionResult
from services.analytics_service import SessionAnalytics
from utils.config import (
    STATUS_LOW_VISIBILITY,
    STATUS_NO_PERSON,
    STATUS_PREDICTED,
    STATUS_UNCERTAIN,
)


def _pred(activity: str, conf: float = 0.85, status: str = STATUS_PREDICTED, pid: int = 1) -> PredictionResult:
    return PredictionResult(
        status=status,
        activity=activity,
        confidence=conf,
        person_id=pid,
    )


def test_analytics_ignores_non_predicted_states_and_merges_segments() -> None:
    analytics = SessionAnalytics(max_segment_gap_seconds=2.5)

    # Non-predicted states must not be counted as activities
    analytics.record_prediction(_pred("No Detection", 0.0, STATUS_NO_PERSON), timestamp=100.0)
    analytics.record_prediction(_pred("Low Visibility", 0.0, STATUS_LOW_VISIBILITY), timestamp=100.5)
    analytics.record_prediction(_pred("Uncertain", 0.3, STATUS_UNCERTAIN), timestamp=101.0)

    summary_empty = analytics.get_summary(now=102.0)
    assert summary_empty["total_predictions"] == 0
    assert summary_empty["total_segments"] == 0
    assert summary_empty["activity_transitions"] == 0

    # 3 consecutive Standing frames -> 1 segment, 0 transitions
    analytics.record_prediction(_pred("Standing", 0.80), timestamp=102.0)
    analytics.record_prediction(_pred("Standing", 0.90), timestamp=103.0)
    analytics.record_prediction(_pred("Standing", 0.85), timestamp=104.0)

    # Switch to Walking -> +1 transition, 2nd segment
    analytics.record_prediction(_pred("Walking", 0.88), timestamp=104.5)
    analytics.record_prediction(_pred("Walking", 0.92), timestamp=106.5)

    summary = analytics.get_summary(now=107.0)
    assert summary["total_predictions"] == 5
    assert summary["total_segments"] == 2
    assert summary["activity_transitions"] == 1
    assert abs(summary["activity_durations"]["Standing"] - 2.0) < 1e-6
    assert abs(summary["activity_durations"]["Walking"] - 2.0) < 1e-6
    assert abs(summary["total_detection_duration_seconds"] - 4.0) < 1e-6
    assert summary["frame_counts"]["Standing"] == 3
    assert summary["frame_counts"]["Walking"] == 2
    assert abs(summary["average_confidence"] - ((0.80 + 0.90 + 0.85 + 0.88 + 0.92) / 5.0)) < 1e-6


def test_analytics_csv_export_and_reset() -> None:
    analytics = SessionAnalytics()
    analytics.record_prediction(_pred("Sitting", 0.91), timestamp=200.0)
    analytics.record_prediction(_pred("Jumping", 0.77), timestamp=201.0)

    csv_text = analytics.export_csv_bytes().decode("utf-8")
    assert "timestamp,iso_time,activity,confidence,person_id,status" in csv_text
    assert "Sitting" in csv_text
    assert "Jumping" in csv_text

    analytics.reset()
    summary = analytics.get_summary()
    assert summary["total_predictions"] == 0
    assert summary["total_segments"] == 0
