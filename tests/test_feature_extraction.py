"""Tests for pose sequence feature extraction, normalization, and missing-landmark handling."""

from __future__ import annotations

import numpy as np
import pytest

from machine_learning.feature_extraction import (
    FEATURE_NAMES,
    extract_features,
    extract_features_batch,
    handle_missing_landmarks,
    normalize_body_coordinates,
    normalize_sequence_shape,
    validate_sequence,
)
from utils.config import LANDMARK_INDICES, NUM_LANDMARKS, SEQUENCE_LENGTH, VALUES_PER_LANDMARK


def make_pose_sequence(mode: str = "Standing") -> np.ndarray:
    """Create a deterministic kinematic 30-frame pose sequence for unit tests."""
    seq = np.zeros((SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK), dtype=np.float32)
    seq[:, :, 3] = 0.95  # high visibility

    t = np.linspace(0.0, 2.0 * np.pi, SEQUENCE_LENGTH, dtype=np.float32)

    for frame_i in range(SEQUENCE_LENGTH):
        hip_y = 0.55
        if mode == "Jumping":
            hip_y = 0.55 - 0.14 * abs(np.sin(t[frame_i] * 1.5))
        elif mode == "Running":
            hip_y = 0.55 - 0.04 * abs(np.sin(t[frame_i] * 2.0))
        elif mode == "Walking":
            hip_y = 0.55 - 0.015 * abs(np.sin(t[frame_i]))

        # Nose & shoulders
        seq[frame_i, LANDMARK_INDICES["nose"], :2] = [0.50, hip_y - 0.30]
        seq[frame_i, LANDMARK_INDICES["left_shoulder"], :2] = [0.44, hip_y - 0.20]
        seq[frame_i, LANDMARK_INDICES["right_shoulder"], :2] = [0.56, hip_y - 0.20]

        # Hips
        seq[frame_i, LANDMARK_INDICES["left_hip"], :2] = [0.45, hip_y]
        seq[frame_i, LANDMARK_INDICES["right_hip"], :2] = [0.55, hip_y]

        if mode == "Sitting":
            # Thighs forward (knees near hip y), ankles below knees
            seq[frame_i, LANDMARK_INDICES["left_knee"], :2] = [0.42, hip_y + 0.02]
            seq[frame_i, LANDMARK_INDICES["right_knee"], :2] = [0.58, hip_y + 0.02]
            seq[frame_i, LANDMARK_INDICES["left_ankle"], :2] = [0.42, hip_y + 0.20]
            seq[frame_i, LANDMARK_INDICES["right_ankle"], :2] = [0.58, hip_y + 0.20]
        elif mode == "Walking":
            stride = 0.05 * np.sin(t[frame_i])
            seq[frame_i, LANDMARK_INDICES["left_knee"], :2] = [0.45 + stride * 0.5, hip_y + 0.14]
            seq[frame_i, LANDMARK_INDICES["right_knee"], :2] = [0.55 - stride * 0.5, hip_y + 0.14]
            seq[frame_i, LANDMARK_INDICES["left_ankle"], :2] = [0.45 + stride, hip_y + 0.28]
            seq[frame_i, LANDMARK_INDICES["right_ankle"], :2] = [0.55 - stride, hip_y + 0.28]
        elif mode == "Running":
            stride = 0.12 * np.sin(t[frame_i] * 2.0)
            seq[frame_i, LANDMARK_INDICES["left_knee"], :2] = [0.45 + stride * 0.6, hip_y + 0.12]
            seq[frame_i, LANDMARK_INDICES["right_knee"], :2] = [0.55 - stride * 0.6, hip_y + 0.12]
            seq[frame_i, LANDMARK_INDICES["left_ankle"], :2] = [0.45 + stride, hip_y + 0.25]
            seq[frame_i, LANDMARK_INDICES["right_ankle"], :2] = [0.55 - stride, hip_y + 0.25]
        else:
            # Standing or Jumping
            seq[frame_i, LANDMARK_INDICES["left_knee"], :2] = [0.46, hip_y + 0.14]
            seq[frame_i, LANDMARK_INDICES["right_knee"], :2] = [0.54, hip_y + 0.14]
            seq[frame_i, LANDMARK_INDICES["left_ankle"], :2] = [0.46, hip_y + 0.28]
            seq[frame_i, LANDMARK_INDICES["right_ankle"], :2] = [0.54, hip_y + 0.28]

        # Elbows & wrists
        arm_swing = 0.09 * np.sin(t[frame_i] * 2.0) if mode == "Running" else 0.03 * np.sin(t[frame_i])
        if mode in ("Standing", "Sitting"):
            arm_swing = 0.0
        seq[frame_i, LANDMARK_INDICES["left_elbow"], :2] = [0.41, hip_y - 0.10]
        seq[frame_i, LANDMARK_INDICES["right_elbow"], :2] = [0.59, hip_y - 0.10]
        seq[frame_i, LANDMARK_INDICES["left_wrist"], :2] = [0.40 - arm_swing, hip_y]
        seq[frame_i, LANDMARK_INDICES["right_wrist"], :2] = [0.60 + arm_swing, hip_y]

    return seq


def test_sequence_shape_variants_and_feature_dimension() -> None:
    seq_3d = make_pose_sequence("Standing")
    f_3d = extract_features(seq_3d)
    f_2d = extract_features(seq_3d.reshape(SEQUENCE_LENGTH, 132))
    f_1d = extract_features(seq_3d.reshape(-1))

    assert f_3d.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f_3d))
    np.testing.assert_allclose(f_3d, f_2d, atol=1e-6)
    np.testing.assert_allclose(f_3d, f_1d, atol=1e-6)

    with pytest.raises(ValueError):
        normalize_sequence_shape(np.zeros((10, 33, 4), dtype=np.float32))


def test_body_relative_translation_and_scale_invariance() -> None:
    base = make_pose_sequence("Sitting")
    shifted_scaled = base.copy()
    shifted_scaled[:, :, 0] = shifted_scaled[:, :, 0] * 0.7 + 0.18
    shifted_scaled[:, :, 1] = shifted_scaled[:, :, 1] * 0.7 - 0.10

    norm_base, _ = normalize_body_coordinates(base)
    norm_shifted, _ = normalize_body_coordinates(shifted_scaled)
    np.testing.assert_allclose(norm_base[:, :, :2], norm_shifted[:, :, :2], atol=1e-4)

    feat_base = extract_features(base)
    feat_shifted = extract_features(shifted_scaled)
    np.testing.assert_allclose(feat_base, feat_shifted, atol=1e-3)


def test_missing_landmark_interpolation_and_invalid_sequence_rejection() -> None:
    seq = make_pose_sequence("Walking")
    # Simulate temporary occlusion of left ankle on frames 10..13
    seq[10:14, LANDMARK_INDICES["left_ankle"], :2] = 0.0
    seq[10:14, LANDMARK_INDICES["left_ankle"], 3] = 0.05

    cleaned = handle_missing_landmarks(seq)
    assert cleaned[11, LANDMARK_INDICES["left_ankle"], 1] > 0.5

    # Completely invisible/empty sequence should fail validation
    empty_seq = np.zeros((SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK), dtype=np.float32)
    ok, reason, _ = validate_sequence(empty_seq)
    assert not ok
    assert "Insufficient" in reason

    # NaN sequence should fail validation
    nan_seq = seq.copy()
    nan_seq[0, 0, 0] = np.nan
    ok_nan, reason_nan, _ = validate_sequence(nan_seq)
    assert not ok_nan
    assert "NaN" in reason_nan


def test_extract_features_batch_and_activity_separability() -> None:
    stand = make_pose_sequence("Standing")
    sit = make_pose_sequence("Sitting")
    jump = make_pose_sequence("Jumping")

    batch = extract_features_batch(np.stack([stand, sit, jump], axis=0))
    assert batch.shape == (3, len(FEATURE_NAMES))

    # Hip-to-knee vertical drop should be smaller for Sitting than Standing
    idx_hip_knee = FEATURE_NAMES.index("hip_to_knee_dy_mean")
    assert batch[1, idx_hip_knee] < batch[0, idx_hip_knee]

    # Raw hip vertical range should be larger for Jumping than Standing
    idx_hip_range = FEATURE_NAMES.index("hip_y_raw_range")
    assert batch[2, idx_hip_range] > batch[0, idx_hip_range]
