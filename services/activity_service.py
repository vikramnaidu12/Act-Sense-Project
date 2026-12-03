"""Activity prediction orchestration and live sequence recording service."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from computer_vision.pose_detection import PoseDetectionResult
from machine_learning.collect_data import SequenceDatasetManager
from machine_learning.predict import ActivityPredictor, PredictionResult, PredictionSmoother, SequenceBuffer
from services.analytics_service import SessionAnalytics
from utils.config import SEQUENCE_LENGTH


@dataclass
class RecordingState:
    """State for live labeled sequence collection inside the dashboard."""

    active: bool = False
    label: str = "Standing"
    subject_id: str = "subject_01"
    target_samples: int = 10
    saved_samples: int = 0
    current_frames: int = 0
    countdown_seconds: float = 3.0
    countdown_remaining: float = 0.0
    started_at: float = 0.0
    last_message: str = "Idle"


class ActivityService:
    """Manages per-person sequence buffers, prediction smoothing, and dataset recording."""

    def __init__(
        self,
        predictor: Optional[ActivityPredictor] = None,
        dataset_manager: Optional[SequenceDatasetManager] = None,
        confidence_threshold: float = 0.55,
        smoothing_window: int = 7,
        min_consensus: int = 4,
        prediction_stride: int = 2,
    ) -> None:
        self.predictor = predictor or ActivityPredictor(confidence_threshold=confidence_threshold)
        self.dataset_manager = dataset_manager or SequenceDatasetManager()
        self.confidence_threshold = float(confidence_threshold)
        self.smoothing_window = int(smoothing_window)
        self.min_consensus = int(min_consensus)
        self.prediction_stride = max(1, int(prediction_stride))

        self._lock = threading.Lock()
        self._buffers: Dict[int, SequenceBuffer] = {}
        self._smoothers: Dict[int, PredictionSmoother] = {}
        self._frame_counters: Dict[int, int] = {}
        self._last_predictions: Dict[int, PredictionResult] = {}

        # Live dataset recording state (primary person)
        self._recording = RecordingState()
        self._recording_frames: List[np.ndarray] = []

    def configure(
        self,
        confidence_threshold: float,
        smoothing_window: int,
        min_consensus: int,
        prediction_stride: int,
    ) -> None:
        """Update runtime smoothing and threshold configuration."""
        with self._lock:
            self.confidence_threshold = float(confidence_threshold)
            self.smoothing_window = int(smoothing_window)
            self.min_consensus = int(min_consensus)
            self.prediction_stride = max(1, int(prediction_stride))
            self.predictor.confidence_threshold = self.confidence_threshold
            self._smoothers.clear()

    def reset_buffers(self) -> None:
        """Clear all per-person sequence buffers and smoothers."""
        with self._lock:
            self._buffers.clear()
            self._smoothers.clear()
            self._frame_counters.clear()
            self._last_predictions.clear()

    def start_recording(
        self,
        label: str,
        target_samples: int = 10,
        subject_id: str = "subject_01",
        countdown_seconds: float = 3.0,
    ) -> None:
        """Start recording labeled 30-frame pose sequences from the primary person."""
        cd = max(0.0, float(countdown_seconds))
        with self._lock:
            self._recording = RecordingState(
                active=True,
                label=label,
                subject_id=subject_id,
                target_samples=max(1, int(target_samples)),
                saved_samples=0,
                current_frames=0,
                countdown_seconds=cd,
                countdown_remaining=cd,
                started_at=time.monotonic(),
                last_message=(
                    f"Get ready ({label}): {math.ceil(cd)}s"
                    if cd > 0
                    else f"Recording '{label}' sequences..."
                ),
            )
            self._recording_frames.clear()

    def stop_recording(self) -> None:
        """Stop an active sequence recording session."""
        with self._lock:
            self._recording.active = False
            self._recording_frames.clear()
            self._recording.current_frames = 0
            self._recording.countdown_remaining = 0.0
            if self._recording.saved_samples > 0:
                self._recording.last_message = (
                    f"Stopped. Saved {self._recording.saved_samples} '{self._recording.label}' sequences."
                )
            else:
                self._recording.last_message = "Recording stopped."

    def get_recording_state(self) -> RecordingState:
        """Return a snapshot of the current recording state."""
        with self._lock:
            cd_rem = self._recording.countdown_remaining
            if self._recording.active and self._recording.countdown_seconds > 0:
                elapsed = time.monotonic() - self._recording.started_at
                cd_rem = max(0.0, self._recording.countdown_seconds - elapsed)
            return RecordingState(
                active=self._recording.active,
                label=self._recording.label,
                subject_id=self._recording.subject_id,
                target_samples=self._recording.target_samples,
                saved_samples=self._recording.saved_samples,
                current_frames=self._recording.current_frames,
                countdown_seconds=self._recording.countdown_seconds,
                countdown_remaining=cd_rem,
                started_at=self._recording.started_at,
                last_message=self._recording.last_message,
            )

    def _get_or_create_person_state(self, person_id: int) -> Tuple[SequenceBuffer, PredictionSmoother]:
        if person_id not in self._buffers:
            self._buffers[person_id] = SequenceBuffer(maxlen=SEQUENCE_LENGTH)
        if person_id not in self._smoothers:
            self._smoothers[person_id] = PredictionSmoother(
                window_size=self.smoothing_window,
                min_consensus=self.min_consensus,
                confidence_threshold=self.confidence_threshold,
            )
        return self._buffers[person_id], self._smoothers[person_id]

    def _handle_recording_frame(self, det: Optional[PoseDetectionResult]) -> None:
        if not self._recording.active:
            return

        if self._recording.countdown_seconds > 0:
            elapsed = time.monotonic() - self._recording.started_at
            remaining = self._recording.countdown_seconds - elapsed
            if remaining > 0.0:
                self._recording.countdown_remaining = remaining
                self._recording.last_message = f"Get ready ({self._recording.label}): {math.ceil(remaining)}s"
                return
            self._recording.countdown_remaining = 0.0

        if det is None:
            self._recording_frames.clear()
            self._recording.current_frames = 0
            self._recording.last_message = "Paused: No person detected in frame"
            return

        if not det.is_body_visible:
            self._recording_frames.clear()
            self._recording.current_frames = 0
            self._recording.last_message = f"Paused: {det.visibility_reason}"
            return

        self._recording_frames.append(det.landmarks.copy())
        self._recording.current_frames = len(self._recording_frames)

        if len(self._recording_frames) >= SEQUENCE_LENGTH:
            seq = np.stack(self._recording_frames[:SEQUENCE_LENGTH], axis=0)
            self._recording_frames.clear()
            self._recording.current_frames = 0
            try:
                self.dataset_manager.save_sequence(
                    sequence=seq,
                    label=self._recording.label,
                    subject_id=self._recording.subject_id,
                )
                self._recording.saved_samples += 1
                self._recording.last_message = (
                    f"Saved {self._recording.saved_samples}/{self._recording.target_samples} "
                    f"for '{self._recording.label}'"
                )
                if self._recording.saved_samples >= self._recording.target_samples:
                    self._recording.active = False
                    self._recording.last_message = (
                        f"Completed {self._recording.saved_samples} '{self._recording.label}' sequences."
                    )
            except ValueError as exc:
                self._recording.last_message = f"Skipped invalid sequence: {exc}"

    def process_tracked_poses(
        self,
        tracked_poses: List[Tuple[int, PoseDetectionResult]],
        analytics: Optional[SessionAnalytics] = None,
    ) -> Dict[int, PredictionResult]:
        """Process tracked poses, run sequence inference, and optionally record analytics/dataset."""
        if not tracked_poses:
            with self._lock:
                self._handle_recording_frame(None)
            return {}

        results: Dict[int, PredictionResult] = {}
        with self._lock:
            for idx, (pid, det) in enumerate(tracked_poses):
                if idx == 0:
                    self._handle_recording_frame(det)

                buf, smoother = self._get_or_create_person_state(pid)
                if not det.is_body_visible:
                    # Do not pollute sequence buffer with severely occluded poses
                    buf.clear()
                    smoother.reset()
                    res = ActivityPredictor.low_visibility_result(
                        reason=det.visibility_reason,
                        person_id=pid,
                    )
                    self._last_predictions[pid] = res
                    results[pid] = res
                    continue

                buf_count = buf.append(det.landmarks)
                if not self.predictor.is_trained:
                    res = PredictionResult(
                        status="MODEL_NOT_TRAINED",
                        activity="Model Not Trained",
                        confidence=0.0,
                        person_id=pid,
                        frames_collected=buf_count,
                        frames_required=SEQUENCE_LENGTH,
                        reason=self.predictor.load_error or "Train a model before live classification.",
                    )
                    self._last_predictions[pid] = res
                    results[pid] = res
                    continue

                if not buf.is_ready:
                    res = ActivityPredictor.buffering_result(frames_collected=buf_count, person_id=pid)
                    self._last_predictions[pid] = res
                    results[pid] = res
                    continue

                count = self._frame_counters.get(pid, 0) + 1
                self._frame_counters[pid] = count

                ran_inference = False
                if count % self.prediction_stride == 0 or pid not in self._last_predictions:
                    seq = buf.get_sequence()
                    if seq is not None:
                        res = self.predictor.predict_sequence(seq, person_id=pid, smoother=smoother)
                        ran_inference = True
                    else:
                        res = ActivityPredictor.buffering_result(frames_collected=buf_count, person_id=pid)
                else:
                    res = self._last_predictions[pid]

                self._last_predictions[pid] = res
                results[pid] = res
                if analytics is not None and ran_inference:
                    analytics.record_prediction(res)

        return results
