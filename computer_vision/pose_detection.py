"""MediaPipe Pose Landmarker detection, visibility checks, smoothing, and visualization."""

from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

from utils.config import (
    ACTIVITY_COLORS,
    NUM_LANDMARKS,
    POSE_LANDMARKER_DOWNLOAD_URL,
    POSE_LANDMARKER_MODEL_PATH,
    REQUIRED_BODY_LANDMARKS,
    VALUES_PER_LANDMARK,
)
from utils.helpers import hex_to_bgr

# Canonical MediaPipe 33-landmark pose skeleton connections
POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


class PoseModelNotFoundError(FileNotFoundError):
    """Raised when the MediaPipe Pose Landmarker .task file is missing."""


def ensure_pose_landmarker_model(
    model_path: Path = POSE_LANDMARKER_MODEL_PATH,
    auto_download: bool = False,
) -> Path:
    """Verify that the MediaPipe Pose Landmarker task file exists, optionally downloading it."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not auto_download:
        raise PoseModelNotFoundError(
            f"Pose Landmarker model not found at '{model_path}'. "
            f"Download it from {POSE_LANDMARKER_DOWNLOAD_URL}"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(POSE_LANDMARKER_DOWNLOAD_URL, str(model_path))
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise PoseModelNotFoundError(f"Failed to download Pose Landmarker model to '{model_path}'.")
    return model_path


class LandmarkSmoother:
    """Exponential moving average (EMA) smoother for 33x4 landmark arrays."""

    def __init__(self, alpha: float = 0.55, min_visibility: float = 0.30) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0.0, 1.0].")
        self.alpha = float(alpha)
        self.min_visibility = float(min_visibility)
        self._state: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear smoother history."""
        self._state = None

    def update(self, landmarks: np.ndarray) -> np.ndarray:
        """Smooth coordinates (x, y, z) while preserving raw visibility scores."""
        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.shape != (NUM_LANDMARKS, VALUES_PER_LANDMARK):
            raise ValueError(
                f"Expected landmarks shape ({NUM_LANDMARKS}, {VALUES_PER_LANDMARK}), got {arr.shape}."
            )

        if self._state is None:
            self._state = arr.copy()
            return self._state.copy()

        smoothed = arr.copy()
        visible_mask = arr[:, 3] >= self.min_visibility
        # Apply EMA to x, y, z where the joint is reliably observed
        smoothed[visible_mask, :3] = (
            self.alpha * arr[visible_mask, :3]
            + (1.0 - self.alpha) * self._state[visible_mask, :3]
        )
        # For briefly occluded joints, decay toward prior position instead of jumping to (0,0)
        occluded_mask = ~visible_mask
        smoothed[occluded_mask, :3] = self._state[occluded_mask, :3]
        self._state = smoothed.copy()
        return smoothed


@dataclass
class PoseDetectionResult:
    """Container for a single detected person's pose landmarks and visibility diagnostics."""

    landmarks: np.ndarray  # (33, 4) smoothed [x, y, z, visibility]
    raw_landmarks: np.ndarray  # (33, 4) raw [x, y, z, visibility]
    bbox: Tuple[float, float, float, float]  # normalized (xmin, ymin, xmax, ymax)
    center: Tuple[float, float]  # normalized (cx, cy)
    is_body_visible: bool
    visible_required_count: int
    total_required_count: int
    overall_visibility: float
    visibility_reason: str

    def to_feature_vector(self) -> np.ndarray:
        """Flatten landmarks into a 132-element vector."""
        return self.landmarks.reshape(-1).astype(np.float32)


def evaluate_body_visibility(
    landmarks: np.ndarray,
    min_landmark_visibility: float = 0.45,
    min_required_visible_ratio: float = 0.75,
    min_overall_visible_ratio: float = 0.50,
) -> Tuple[bool, int, float, str]:
    """Assess whether enough core body landmarks are visible and inside frame bounds."""
    if landmarks.shape != (NUM_LANDMARKS, VALUES_PER_LANDMARK):
        return False, 0, 0.0, "Invalid landmark shape"

    vis = landmarks[:, 3]
    in_bounds = (
        (landmarks[:, 0] >= -0.05)
        & (landmarks[:, 0] <= 1.05)
        & (landmarks[:, 1] >= -0.05)
        & (landmarks[:, 1] <= 1.05)
    )
    valid_mask = (vis >= min_landmark_visibility) & in_bounds

    required_indices = list(REQUIRED_BODY_LANDMARKS)
    visible_required = int(np.sum(valid_mask[required_indices]))
    required_ratio = visible_required / float(len(required_indices))
    overall_ratio = float(np.mean(valid_mask))

    if visible_required == 0:
        return False, visible_required, overall_ratio, "No core body landmarks visible"

    # Check if hips/legs are missing specifically to give helpful user guidance
    lower_body_indices = [23, 24, 25, 26, 27, 28]
    lower_visible = int(np.sum(valid_mask[lower_body_indices]))
    if lower_visible < 3:
        return (
            False,
            visible_required,
            overall_ratio,
            "Lower body out of frame — step back so hips and legs are visible",
        )

    if required_ratio < min_required_visible_ratio:
        return (
            False,
            visible_required,
            overall_ratio,
            f"Partial body detected ({visible_required}/{len(required_indices)} core joints)",
        )

    if overall_ratio < min_overall_visible_ratio:
        return (
            False,
            visible_required,
            overall_ratio,
            "Insufficient overall body visibility",
        )

    return True, visible_required, overall_ratio, "Full body visible"


def compute_pose_geometry(landmarks: np.ndarray) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
    """Compute normalized bounding box and mid-hip (or visible mean) center."""
    visible = landmarks[:, 3] >= 0.30
    pts = landmarks[visible, :2] if np.any(visible) else landmarks[:, :2]
    xmin = float(np.clip(np.min(pts[:, 0]), 0.0, 1.0))
    ymin = float(np.clip(np.min(pts[:, 1]), 0.0, 1.0))
    xmax = float(np.clip(np.max(pts[:, 0]), 0.0, 1.0))
    ymax = float(np.clip(np.max(pts[:, 1]), 0.0, 1.0))

    # Mid-hip center when hips are visible, otherwise bbox center
    if landmarks[23, 3] >= 0.30 and landmarks[24, 3] >= 0.30:
        cx = float((landmarks[23, 0] + landmarks[24, 0]) * 0.5)
        cy = float((landmarks[23, 1] + landmarks[24, 1]) * 0.5)
    else:
        cx = (xmin + xmax) * 0.5
        cy = (ymin + ymax) * 0.5
    return (xmin, ymin, xmax, ymax), (cx, cy)


class PoseDetector:
    """Wrapper around MediaPipe PoseLandmarker (Tasks API) optimized for CPU inference."""

    def __init__(
        self,
        model_path: Path = POSE_LANDMARKER_MODEL_PATH,
        num_poses: int = 1,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        min_landmark_visibility: float = 0.45,
        min_required_visible_ratio: float = 0.75,
        min_overall_visible_ratio: float = 0.50,
        smoothing_alpha: float = 0.55,
        auto_download_model: bool = False,
    ) -> None:
        resolved_path = ensure_pose_landmarker_model(
            model_path=model_path,
            auto_download=auto_download_model,
        )
        self.model_path = resolved_path
        self.num_poses = max(1, int(num_poses))
        self.min_landmark_visibility = float(min_landmark_visibility)
        self.min_required_visible_ratio = float(min_required_visible_ratio)
        self.min_overall_visible_ratio = float(min_overall_visible_ratio)
        self.smoothing_alpha = float(smoothing_alpha)

        self._lock = threading.Lock()
        self._last_timestamp_ms: int = 0
        self._default_smoother = LandmarkSmoother(
            alpha=self.smoothing_alpha,
            min_visibility=0.25,
        )

        vision = mp.tasks.vision
        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=self.num_poses,
            min_pose_detection_confidence=float(min_pose_detection_confidence),
            min_pose_presence_confidence=float(min_pose_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        if timestamp_ms is None:
            candidate = int(time.monotonic() * 1000)
        else:
            candidate = int(timestamp_ms)
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def detect(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        apply_default_smoothing: bool = True,
    ) -> List[PoseDetectionResult]:
        """Run pose estimation on a BGR frame and return PoseDetectionResult objects."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        with self._lock:
            if self._landmarker is None:
                return []
            ts = self._next_timestamp_ms(timestamp_ms)
            result = self._landmarker.detect_for_video(mp_image, ts)

        if not result.pose_landmarks:
            if apply_default_smoothing and self.num_poses == 1:
                self._default_smoother.reset()
            return []

        detections: List[PoseDetectionResult] = []
        for idx, pose in enumerate(result.pose_landmarks):
            raw = np.zeros((NUM_LANDMARKS, VALUES_PER_LANDMARK), dtype=np.float32)
            for lm_idx, lm in enumerate(pose[:NUM_LANDMARKS]):
                raw[lm_idx, 0] = float(lm.x)
                raw[lm_idx, 1] = float(lm.y)
                raw[lm_idx, 2] = float(lm.z)
                raw[lm_idx, 3] = float(getattr(lm, "visibility", 1.0) or 0.0)

            if apply_default_smoothing and self.num_poses == 1 and idx == 0:
                landmarks = self._default_smoother.update(raw)
            else:
                landmarks = raw.copy()

            is_vis, vis_req, overall_vis, reason = evaluate_body_visibility(
                landmarks=landmarks,
                min_landmark_visibility=self.min_landmark_visibility,
                min_required_visible_ratio=self.min_required_visible_ratio,
                min_overall_visible_ratio=self.min_overall_visible_ratio,
            )
            bbox, center = compute_pose_geometry(landmarks)
            detections.append(
                PoseDetectionResult(
                    landmarks=landmarks,
                    raw_landmarks=raw,
                    bbox=bbox,
                    center=center,
                    is_body_visible=is_vis,
                    visible_required_count=vis_req,
                    total_required_count=len(REQUIRED_BODY_LANDMARKS),
                    overall_visibility=overall_vis,
                    visibility_reason=reason,
                )
            )
        return detections

    def draw_skeleton(
        self,
        bgr_frame: np.ndarray,
        detections: Sequence[PoseDetectionResult],
        person_ids: Optional[Sequence[int]] = None,
        activity_labels: Optional[Dict[int, str]] = None,
        min_draw_visibility: float = 0.30,
    ) -> np.ndarray:
        """Render a clean, high-contrast pose skeleton and person badge onto a BGR frame."""
        annotated = bgr_frame.copy()
        height, width = annotated.shape[:2]

        for idx, det in enumerate(detections):
            pid = person_ids[idx] if person_ids and idx < len(person_ids) else idx + 1
            label = activity_labels.get(pid) if activity_labels else None
            accent_hex = ACTIVITY_COLORS.get(label or "", "#3B82F6")
            accent_bgr = hex_to_bgr(accent_hex)
            line_bgr = (210, 180, 110) if det.is_body_visible else (120, 120, 140)

            lm = det.landmarks
            coords = [
                (int(round(lm[i, 0] * width)), int(round(lm[i, 1] * height)))
                for i in range(NUM_LANDMARKS)
            ]

            # Draw skeleton bone connections
            for start_i, end_i in POSE_CONNECTIONS:
                if lm[start_i, 3] >= min_draw_visibility and lm[end_i, 3] >= min_draw_visibility:
                    cv2.line(
                        annotated,
                        coords[start_i],
                        coords[end_i],
                        line_bgr,
                        2,
                        cv2.LINE_AA,
                    )

            # Draw joint nodes
            for joint_i in range(NUM_LANDMARKS):
                if lm[joint_i, 3] >= min_draw_visibility:
                    radius = 4 if joint_i in REQUIRED_BODY_LANDMARKS else 3
                    cv2.circle(annotated, coords[joint_i], radius + 1, (15, 23, 42), -1, cv2.LINE_AA)
                    cv2.circle(annotated, coords[joint_i], radius, accent_bgr, -1, cv2.LINE_AA)

            # Draw subtle top badge above person's bounding box
            xmin, ymin, xmax, ymax = det.bbox
            bx1 = max(8, int(xmin * width))
            by1 = max(28, int(ymin * height) - 8)
            badge_text = f"P{pid}"
            if label:
                badge_text = f"P{pid} | {label}"
            elif not det.is_body_visible:
                badge_text = f"P{pid} | Partial Pose"

            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(
                annotated,
                (bx1, by1 - th - 10),
                (bx1 + tw + 14, by1 + 4),
                (17, 24, 39),
                -1,
            )
            cv2.rectangle(
                annotated,
                (bx1, by1 - th - 10),
                (bx1 + tw + 14, by1 + 4),
                accent_bgr,
                1,
            )
            cv2.putText(
                annotated,
                badge_text,
                (bx1 + 7, by1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (241, 245, 249),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def close(self) -> None:
        """Release MediaPipe PoseLandmarker resources."""
        with self._lock:
            if hasattr(self, "_landmarker") and self._landmarker is not None:
                try:
                    self._landmarker.close()
                finally:
                    self._landmarker = None
