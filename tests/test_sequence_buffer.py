"""Tests for SequenceBuffer, LandmarkSmoother, PersonTracker, and PoseDetector."""

from __future__ import annotations

import numpy as np
import pytest

from computer_vision.pose_detection import LandmarkSmoother, PoseDetectionResult, PoseDetector
from computer_vision.tracking import PersonTracker
from machine_learning.predict import SequenceBuffer
from utils.config import NUM_LANDMARKS, POSE_LANDMARKER_MODEL_PATH, SEQUENCE_LENGTH, VALUES_PER_LANDMARK


def test_sequence_buffer_sliding_window() -> None:
    buf = SequenceBuffer(maxlen=SEQUENCE_LENGTH)
    assert not buf.is_ready
    assert buf.get_sequence() is None

    for i in range(SEQUENCE_LENGTH - 1):
        frame = np.full((NUM_LANDMARKS, VALUES_PER_LANDMARK), float(i), dtype=np.float32)
        assert buf.append(frame) == i + 1
        assert not buf.is_ready

    frame_last = np.full((NUM_LANDMARKS, VALUES_PER_LANDMARK), 29.0, dtype=np.float32)
    assert buf.append(frame_last) == SEQUENCE_LENGTH
    assert buf.is_ready

    seq = buf.get_sequence()
    assert seq is not None
    assert seq.shape == (SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK)
    assert seq[0, 0, 0] == 0.0
    assert seq[-1, 0, 0] == 29.0

    # Appending another frame slides the window forward
    buf.append(np.full((NUM_LANDMARKS, VALUES_PER_LANDMARK), 30.0, dtype=np.float32))
    seq2 = buf.get_sequence()
    assert seq2 is not None
    assert seq2[0, 0, 0] == 1.0
    assert seq2[-1, 0, 0] == 30.0

    with pytest.raises(ValueError):
        buf.append(np.zeros((10, 4), dtype=np.float32))

    buf.clear()
    assert buf.count == 0
    assert not buf.is_ready


def test_landmark_smoother_reduces_jitter_and_handles_occlusion() -> None:
    smoother = LandmarkSmoother(alpha=0.5, min_visibility=0.3)
    base = np.full((NUM_LANDMARKS, VALUES_PER_LANDMARK), 0.5, dtype=np.float32)
    base[:, 3] = 0.9

    first = smoother.update(base)
    np.testing.assert_allclose(first, base)

    spike = base.copy()
    spike[:, :2] = 0.9
    smoothed = smoother.update(spike)
    assert np.allclose(smoothed[:, :2], 0.7, atol=1e-5)

    # Occluded landmark should hold prior smoothed coordinate rather than jumping to 0
    occluded = base.copy()
    occluded[0, :2] = 0.0
    occluded[0, 3] = 0.05
    held = smoother.update(occluded)
    assert np.isclose(held[0, 0], 0.7, atol=1e-5)


def test_person_tracker_maintains_stable_ids() -> None:
    tracker = PersonTracker(max_tracks=2, max_distance=0.25, max_missing_frames=5)
    raw1 = np.full((NUM_LANDMARKS, VALUES_PER_LANDMARK), 0.3, dtype=np.float32)
    raw1[:, 3] = 0.9
    det1 = PoseDetectionResult(
        landmarks=raw1,
        raw_landmarks=raw1,
        bbox=(0.2, 0.2, 0.4, 0.8),
        center=(0.3, 0.5),
        is_body_visible=True,
        visible_required_count=8,
        total_required_count=8,
        overall_visibility=0.9,
        visibility_reason="Full body visible",
    )

    tracked1 = tracker.update([det1])
    assert len(tracked1) == 1
    pid1 = tracked1[0][0]

    # Slightly moved person should keep the same ID
    det1_moved = PoseDetectionResult(
        landmarks=raw1 + 0.02,
        raw_landmarks=raw1 + 0.02,
        bbox=(0.22, 0.2, 0.42, 0.8),
        center=(0.33, 0.51),
        is_body_visible=True,
        visible_required_count=8,
        total_required_count=8,
        overall_visibility=0.9,
        visibility_reason="Full body visible",
    )
    tracked2 = tracker.update([det1_moved])
    assert tracked2[0][0] == pid1


def test_pose_detector_initializes_and_handles_blank_frame(shared_pipeline: object) -> None:
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = shared_pipeline.pose_detector.detect(blank_frame, timestamp_ms=100)
    assert detections == []
