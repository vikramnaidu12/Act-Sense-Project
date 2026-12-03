"""Temporal kinematic feature extraction from 30-frame MediaPipe pose sequences."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from utils.config import (
    FRAME_FEATURE_COUNT,
    LANDMARK_INDICES,
    NUM_LANDMARKS,
    RAW_SEQUENCE_VALUES,
    REQUIRED_BODY_LANDMARKS,
    SEQUENCE_LENGTH,
    VALUES_PER_LANDMARK,
)

# Selected key joints for summary spatial & velocity statistics
_KEY_JOINT_NAMES: Tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

_VELOCITY_JOINT_NAMES: Tuple[str, ...] = (
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_hip",
    "right_hip",
)


def _build_feature_names() -> List[str]:
    names: List[str] = []

    # 1. Joint angles (7 angles x 5 stats)
    angle_names = (
        "left_knee_angle",
        "right_knee_angle",
        "left_hip_angle",
        "right_hip_angle",
        "left_elbow_angle",
        "right_elbow_angle",
        "torso_tilt_angle",
    )
    for angle in angle_names:
        for stat in ("mean", "std", "min", "max", "range"):
            names.append(f"{angle}_{stat}")

    # 2. Postural ratios (7 ratios x 4 stats)
    ratio_names = (
        "hip_to_ankle_dy",
        "hip_to_knee_dy",
        "knee_to_ankle_dy",
        "shoulder_to_ankle_dy",
        "stance_width_dx",
        "wrist_spread_dx",
        "wrist_height_rel_hip",
    )
    for ratio in ratio_names:
        for stat in ("mean", "std", "min", "max"):
            names.append(f"{ratio}_{stat}")

    # 3. Joint velocities (8 joints x 4 stats)
    for jname in _VELOCITY_JOINT_NAMES:
        for stat in ("speed_mean", "speed_std", "speed_max", "speed_rms"):
            names.append(f"{jname}_{stat}")

    # 4. Global & bounce dynamics (10 features)
    names.extend(
        [
            "hip_y_raw_std",
            "hip_y_raw_range",
            "hip_vy_mean_abs",
            "hip_vy_max_abs",
            "hip_ay_rms",
            "hip_y_oscillations",
            "ankle_y_diff_std",
            "ankle_x_diff_range",
            "body_total_energy",
            "mean_visibility",
        ]
    )

    # 5. Normalized spatial coordinates for key joints (13 joints x 2 axes x 2 stats)
    for jname in _KEY_JOINT_NAMES:
        for axis in ("x", "y"):
            for stat in ("mean", "std"):
                names.append(f"norm_{jname}_{axis}_{stat}")

    return names


FEATURE_NAMES: List[str] = _build_feature_names()


def normalize_sequence_shape(sequence: np.ndarray) -> np.ndarray:
    """Convert supported sequence shapes ((30,33,4), (30,132), (3960,)) to (30, 33, 4)."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.shape == (SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK):
        return arr.copy()
    if arr.shape == (SEQUENCE_LENGTH, FRAME_FEATURE_COUNT):
        return arr.reshape(SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK).copy()
    if arr.shape == (RAW_SEQUENCE_VALUES,):
        return arr.reshape(SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK).copy()
    raise ValueError(
        f"Unsupported sequence shape {arr.shape}. Expected (30, 33, 4), (30, 132), or (3960,)."
    )


def validate_sequence(
    sequence: np.ndarray,
    min_visibility: float = 0.25,
    min_valid_frame_ratio: float = 0.40,
) -> Tuple[bool, str, float]:
    """Validate sequence shape, finiteness, and minimum landmark visibility."""
    try:
        seq = normalize_sequence_shape(sequence)
    except ValueError as exc:
        return False, str(exc), 0.0

    if not np.all(np.isfinite(seq)):
        return False, "Sequence contains NaN or Inf values", 0.0

    req_idx = list(REQUIRED_BODY_LANDMARKS)
    vis = seq[:, req_idx, 3]
    frame_vis_counts = np.mean(vis >= min_visibility, axis=1)
    valid_frames = float(np.mean(frame_vis_counts >= 0.5))
    mean_vis = float(np.mean(np.clip(vis, 0.0, 1.0)))

    if mean_vis < 0.10 or valid_frames < min_valid_frame_ratio:
        return (
            False,
            f"Insufficient valid pose frames ({valid_frames:.0%} valid, mean visibility {mean_vis:.2f})",
            mean_vis,
        )

    return True, "Valid sequence", mean_vis


def handle_missing_landmarks(seq: np.ndarray, min_visibility: float = 0.20) -> np.ndarray:
    """Sanitize NaNs and linearly interpolate briefly occluded landmarks over time."""
    cleaned = np.nan_to_num(seq.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    frames = np.arange(cleaned.shape[0], dtype=np.float32)

    for lm_idx in range(NUM_LANDMARKS):
        vis = cleaned[:, lm_idx, 3]
        valid = vis >= min_visibility
        if np.all(valid):
            continue
        if np.sum(valid) >= 2:
            for coord_idx in range(3):
                cleaned[:, lm_idx, coord_idx] = np.interp(
                    frames,
                    frames[valid],
                    cleaned[valid, lm_idx, coord_idx],
                )
        elif np.sum(valid) == 1:
            valid_pos = cleaned[valid, lm_idx, :3][0]
            cleaned[~valid, lm_idx, :3] = valid_pos

    return cleaned


def normalize_body_coordinates(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Center coordinates on mid-hip and scale by median torso length across frames.

    Returns:
        norm_xyz: (T, 33, 3) body-relative coordinates.
        torso_scales: (T,) torso lengths in original image units.
    """
    xyz = seq[:, :, :3].copy()
    vis = seq[:, :, 3]

    lh, rh = LANDMARK_INDICES["left_hip"], LANDMARK_INDICES["right_hip"]
    ls, rs = LANDMARK_INDICES["left_shoulder"], LANDMARK_INDICES["right_shoulder"]

    # Mid-hip per frame (fallback to mid-shoulder if hips are completely missing)
    hips_visible = (vis[:, lh] >= 0.15) & (vis[:, rh] >= 0.15)
    mid_hip = (xyz[:, lh, :] + xyz[:, rh, :]) * 0.5
    mid_shoulder = (xyz[:, ls, :] + xyz[:, rs, :]) * 0.5
    center = np.where(hips_visible[:, None], mid_hip, mid_shoulder)

    # Torso height per frame (2D xy distance is more stable than noisy depth z)
    torso_vec = mid_shoulder[:, :2] - mid_hip[:, :2]
    torso_len = np.linalg.norm(torso_vec, axis=1)
    valid_torso = torso_len[torso_len > 1e-3]
    scale = float(np.median(valid_torso)) if valid_torso.size > 0 else 0.25
    scale = max(scale, 1e-3)

    norm_xyz = (xyz - center[:, None, :]) / scale
    return norm_xyz, torso_len


def _compute_angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute angle (in degrees, 0..180) at vertex b formed by points a-b-c over T frames."""
    ba = a[:, :2] - b[:, :2]
    bc = c[:, :2] - b[:, :2]
    norm_ba = np.linalg.norm(ba, axis=1)
    norm_bc = np.linalg.norm(bc, axis=1)
    denom = np.maximum(norm_ba * norm_bc, 1e-6)
    cos_angle = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def _summary_stats_5(values: np.ndarray) -> List[float]:
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
        float(np.max(values) - np.min(values)),
    ]


def _summary_stats_4(values: np.ndarray) -> List[float]:
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
    ]


def extract_features(sequence: np.ndarray, strict_validation: bool = False) -> np.ndarray:
    """Extract a fixed-length temporal/kinematic feature vector from a 30-frame pose sequence."""
    seq = normalize_sequence_shape(sequence)
    if strict_validation:
        is_valid, reason, _ = validate_sequence(seq)
        if not is_valid:
            raise ValueError(reason)

    cleaned = handle_missing_landmarks(seq)
    norm_xyz, torso_len = normalize_body_coordinates(cleaned)
    scale = max(float(np.median(torso_len[torso_len > 1e-3])) if np.any(torso_len > 1e-3) else 0.25, 1e-3)

    idx = LANDMARK_INDICES
    features: List[float] = []

    # 1. Joint angles
    left_knee_ang = _compute_angle_2d(norm_xyz[:, idx["left_hip"]], norm_xyz[:, idx["left_knee"]], norm_xyz[:, idx["left_ankle"]])
    right_knee_ang = _compute_angle_2d(norm_xyz[:, idx["right_hip"]], norm_xyz[:, idx["right_knee"]], norm_xyz[:, idx["right_ankle"]])
    left_hip_ang = _compute_angle_2d(norm_xyz[:, idx["left_shoulder"]], norm_xyz[:, idx["left_hip"]], norm_xyz[:, idx["left_knee"]])
    right_hip_ang = _compute_angle_2d(norm_xyz[:, idx["right_shoulder"]], norm_xyz[:, idx["right_hip"]], norm_xyz[:, idx["right_knee"]])
    left_elbow_ang = _compute_angle_2d(norm_xyz[:, idx["left_shoulder"]], norm_xyz[:, idx["left_elbow"]], norm_xyz[:, idx["left_wrist"]])
    right_elbow_ang = _compute_angle_2d(norm_xyz[:, idx["right_shoulder"]], norm_xyz[:, idx["right_elbow"]], norm_xyz[:, idx["right_wrist"]])

    mid_hip = (norm_xyz[:, idx["left_hip"]] + norm_xyz[:, idx["right_hip"]]) * 0.5
    mid_shoulder = (norm_xyz[:, idx["left_shoulder"]] + norm_xyz[:, idx["right_shoulder"]]) * 0.5
    torso_delta = mid_shoulder[:, :2] - mid_hip[:, :2]
    # Angle of torso relative to vertical upward vector (0, -1) in image coords
    torso_norm = np.maximum(np.linalg.norm(torso_delta, axis=1), 1e-6)
    cos_torso = np.clip(-torso_delta[:, 1] / torso_norm, -1.0, 1.0)
    torso_tilt = np.degrees(np.arccos(cos_torso))

    for arr in (
        left_knee_ang,
        right_knee_ang,
        left_hip_ang,
        right_hip_ang,
        left_elbow_ang,
        right_elbow_ang,
        torso_tilt,
    ):
        features.extend(_summary_stats_5(arr))

    # 2. Postural ratios (in normalized body coordinates; y increases downward)
    mid_knee = (norm_xyz[:, idx["left_knee"]] + norm_xyz[:, idx["right_knee"]]) * 0.5
    mid_ankle = (norm_xyz[:, idx["left_ankle"]] + norm_xyz[:, idx["right_ankle"]]) * 0.5
    mid_wrist = (norm_xyz[:, idx["left_wrist"]] + norm_xyz[:, idx["right_wrist"]]) * 0.5

    hip_to_ankle_dy = mid_ankle[:, 1] - mid_hip[:, 1]
    hip_to_knee_dy = mid_knee[:, 1] - mid_hip[:, 1]
    knee_to_ankle_dy = mid_ankle[:, 1] - mid_knee[:, 1]
    shoulder_to_ankle_dy = mid_ankle[:, 1] - mid_shoulder[:, 1]
    stance_width_dx = np.abs(norm_xyz[:, idx["left_ankle"], 0] - norm_xyz[:, idx["right_ankle"], 0])
    wrist_spread_dx = np.abs(norm_xyz[:, idx["left_wrist"], 0] - norm_xyz[:, idx["right_wrist"], 0])
    wrist_height_rel_hip = mid_hip[:, 1] - mid_wrist[:, 1]  # positive if wrists above hips

    for arr in (
        hip_to_ankle_dy,
        hip_to_knee_dy,
        knee_to_ankle_dy,
        shoulder_to_ankle_dy,
        stance_width_dx,
        wrist_spread_dx,
        wrist_height_rel_hip,
    ):
        features.extend(_summary_stats_4(arr))

    # 3. Joint velocities on body-normalized 2D coordinates
    vel_2d = np.diff(norm_xyz[:, :, :2], axis=0)  # (T-1, 33, 2)
    for jname in _VELOCITY_JOINT_NAMES:
        j_idx = idx[jname]
        speeds = np.linalg.norm(vel_2d[:, j_idx, :], axis=1)
        features.extend(
            [
                float(np.mean(speeds)),
                float(np.std(speeds)),
                float(np.max(speeds)),
                float(np.sqrt(np.mean(speeds ** 2))),
            ]
        )

    # 4. Global raw vertical dynamics (scaled by torso size so jumping & running are clear)
    raw_mid_hip_y = ((cleaned[:, idx["left_hip"], 1] + cleaned[:, idx["right_hip"], 1]) * 0.5) / scale
    hip_vy = np.diff(raw_mid_hip_y)
    hip_ay = np.diff(hip_vy) if hip_vy.size >= 2 else np.zeros(1, dtype=np.float32)

    # Oscillation count around mean vertical hip position
    centered_hip_y = raw_mid_hip_y - np.mean(raw_mid_hip_y)
    signs = np.sign(centered_hip_y)
    oscillations = float(np.sum(np.abs(np.diff(signs)) > 0))

    ankle_y_diff = norm_xyz[:, idx["left_ankle"], 1] - norm_xyz[:, idx["right_ankle"], 1]
    ankle_x_diff = norm_xyz[:, idx["left_ankle"], 0] - norm_xyz[:, idx["right_ankle"], 0]
    body_energy = float(np.mean(np.sum(vel_2d[:, list(REQUIRED_BODY_LANDMARKS), :] ** 2, axis=(1, 2))))
    mean_vis = float(np.mean(cleaned[:, list(REQUIRED_BODY_LANDMARKS), 3]))

    features.extend(
        [
            float(np.std(raw_mid_hip_y)),
            float(np.max(raw_mid_hip_y) - np.min(raw_mid_hip_y)),
            float(np.mean(np.abs(hip_vy))),
            float(np.max(np.abs(hip_vy))),
            float(np.sqrt(np.mean(hip_ay ** 2))),
            oscillations,
            float(np.std(ankle_y_diff)),
            float(np.max(ankle_x_diff) - np.min(ankle_x_diff)),
            body_energy,
            mean_vis,
        ]
    )

    # 5. Summary spatial coordinates for key joints
    for jname in _KEY_JOINT_NAMES:
        j_idx = idx[jname]
        features.append(float(np.mean(norm_xyz[:, j_idx, 0])))
        features.append(float(np.std(norm_xyz[:, j_idx, 0])))
        features.append(float(np.mean(norm_xyz[:, j_idx, 1])))
        features.append(float(np.std(norm_xyz[:, j_idx, 1])))

    vec = np.asarray(features, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_features_batch(sequences: np.ndarray, strict_validation: bool = False) -> np.ndarray:
    """Extract features for a batch of sequences (N, 30, 33, 4) or (N, 30, 132)."""
    if len(sequences) == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    rows = [extract_features(seq, strict_validation=strict_validation) for seq in sequences]
    return np.vstack(rows).astype(np.float32)
