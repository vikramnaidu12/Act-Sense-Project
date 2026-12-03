"""Real-time sequence buffering, ML activity prediction, and temporal smoothing."""

from __future__ import annotations

import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np

from machine_learning.feature_extraction import extract_features, validate_sequence
from utils.config import (
    ACTIVITY_MODEL_PATH,
    MODEL_METADATA_PATH,
    NUM_LANDMARKS,
    SEQUENCE_LENGTH,
    STATUS_BUFFERING,
    STATUS_LOW_VISIBILITY,
    STATUS_MODEL_NOT_TRAINED,
    STATUS_NO_PERSON,
    STATUS_PREDICTED,
    STATUS_UNCERTAIN,
    VALUES_PER_LANDMARK,
)
from utils.helpers import load_json


@dataclass
class PredictionResult:
    """Structured prediction output from the ML pipeline."""

    status: str
    activity: str
    confidence: float
    probabilities: Dict[str, float] = field(default_factory=dict)
    person_id: int = 1
    frames_collected: int = 0
    frames_required: int = SEQUENCE_LENGTH
    reason: str = ""


class SequenceBuffer:
    """Thread-safe sliding window of the latest N pose landmark frames."""

    def __init__(self, maxlen: int = SEQUENCE_LENGTH) -> None:
        self.maxlen = int(maxlen)
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def append(self, landmarks: np.ndarray) -> int:
        """Append a (33, 4) landmark frame and return current buffer length."""
        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.shape != (NUM_LANDMARKS, VALUES_PER_LANDMARK):
            raise ValueError(
                f"Expected frame landmarks shape ({NUM_LANDMARKS}, {VALUES_PER_LANDMARK}), got {arr.shape}."
            )
        with self._lock:
            self._buffer.append(arr.copy())
            return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        """Return True when the sliding window has accumulated maxlen frames."""
        with self._lock:
            return len(self._buffer) >= self.maxlen

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def get_sequence(self) -> Optional[np.ndarray]:
        """Return a (maxlen, 33, 4) array if ready, else None."""
        with self._lock:
            if len(self._buffer) < self.maxlen:
                return None
            return np.stack(list(self._buffer), axis=0).astype(np.float32)

    def clear(self) -> None:
        """Reset buffered frames."""
        with self._lock:
            self._buffer.clear()


class PredictionSmoother:
    """Temporal prediction smoother combining probability averaging and consensus voting."""

    def __init__(
        self,
        window_size: int = 7,
        min_consensus: int = 4,
        confidence_threshold: float = 0.55,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.min_consensus = max(1, min(int(min_consensus), self.window_size))
        self.confidence_threshold = float(confidence_threshold)
        self._label_history: Deque[str] = deque(maxlen=self.window_size)
        self._prob_history: Deque[Dict[str, float]] = deque(maxlen=self.window_size)
        self._last_confirmed: Optional[str] = None

    def reset(self) -> None:
        self._label_history.clear()
        self._prob_history.clear()
        self._last_confirmed = None

    def update(
        self,
        raw_label: str,
        raw_confidence: float,
        probabilities: Dict[str, float],
    ) -> tuple[str, str, float, Dict[str, float]]:
        """Smooth a raw model prediction and return (status, activity, confidence, avg_probs)."""
        self._label_history.append(raw_label)
        self._prob_history.append(dict(probabilities))

        # Average class probabilities across the smoothing window
        all_classes = sorted({cls for p in self._prob_history for cls in p.keys()})
        avg_probs: Dict[str, float] = {}
        for cls in all_classes:
            avg_probs[cls] = float(
                np.mean([p.get(cls, 0.0) for p in self._prob_history])
            )

        best_label = max(avg_probs, key=avg_probs.get) if avg_probs else raw_label
        best_conf = float(avg_probs.get(best_label, raw_confidence))

        counts = Counter(self._label_history)
        candidate_votes = counts.get(best_label, 0)
        required_consensus = min(self.min_consensus, len(self._label_history))

        # Require temporal consensus before switching away from previous confirmed activity
        if self._last_confirmed is not None and best_label != self._last_confirmed:
            if candidate_votes < required_consensus:
                held_label = self._last_confirmed
                held_conf = float(avg_probs.get(held_label, 0.0))
                if held_conf >= self.confidence_threshold:
                    return STATUS_PREDICTED, held_label, held_conf, avg_probs
                return STATUS_UNCERTAIN, "Uncertain", best_conf, avg_probs

        # Enforce minimum confidence threshold on the chosen label
        if best_conf < self.confidence_threshold:
            return STATUS_UNCERTAIN, "Uncertain", best_conf, avg_probs

        if candidate_votes >= required_consensus:
            self._last_confirmed = best_label
            return STATUS_PREDICTED, best_label, best_conf, avg_probs

        # Not enough consensus yet, hold previous confirmed if still confident
        if self._last_confirmed is not None:
            held_conf = float(avg_probs.get(self._last_confirmed, 0.0))
            if held_conf >= self.confidence_threshold:
                return STATUS_PREDICTED, self._last_confirmed, held_conf, avg_probs

        self._last_confirmed = best_label
        return STATUS_PREDICTED, best_label, best_conf, avg_probs


class ActivityPredictor:
    """Loads a trained sklearn HAR model once and classifies 30-frame pose sequences."""

    def __init__(
        self,
        model_path: Path = ACTIVITY_MODEL_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
        confidence_threshold: float = 0.55,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.confidence_threshold = float(confidence_threshold)

        self._lock = threading.Lock()
        self._model: Optional[Any] = None
        self._metadata: Dict[str, Any] = {}
        self._classes: List[str] = []
        self._load_error: Optional[str] = None
        self.reload()

    def reload(self) -> bool:
        """Load or reload the serialized classifier and metadata from disk."""
        with self._lock:
            self._model = None
            self._metadata = {}
            self._classes = []
            self._load_error = None

            if not self.model_path.exists():
                self._load_error = (
                    "No trained activity model found. Collect labeled sequences and train the model first."
                )
                return False

            try:
                loaded = joblib.load(self.model_path)
                if not hasattr(loaded, "predict") or not hasattr(loaded, "predict_proba"):
                    raise TypeError("Loaded artifact does not implement predict and predict_proba.")
                self._model = loaded
                self._metadata = load_json(self.metadata_path)
                self._classes = [str(c) for c in getattr(loaded, "classes_", self._metadata.get("classes", []))]
                return True
            except Exception as exc:
                self._load_error = f"Failed to load trained model: {exc}"
                return False

    @property
    def is_trained(self) -> bool:
        """Return True only if a genuine trained model was successfully loaded."""
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    @property
    def classes(self) -> List[str]:
        return list(self._classes)

    def predict_sequence(
        self,
        sequence: np.ndarray,
        person_id: int = 1,
        smoother: Optional[PredictionSmoother] = None,
    ) -> PredictionResult:
        """Classify a single (30, 33, 4) pose sequence."""
        if not self.is_trained:
            return PredictionResult(
                status=STATUS_MODEL_NOT_TRAINED,
                activity="Model Not Trained",
                confidence=0.0,
                person_id=person_id,
                frames_collected=SEQUENCE_LENGTH,
                frames_required=SEQUENCE_LENGTH,
                reason=self._load_error or "Model is not trained.",
            )

        is_valid, reason, _ = validate_sequence(sequence)
        if not is_valid:
            return PredictionResult(
                status=STATUS_LOW_VISIBILITY,
                activity="Low Visibility",
                confidence=0.0,
                person_id=person_id,
                frames_collected=SEQUENCE_LENGTH,
                frames_required=SEQUENCE_LENGTH,
                reason=reason,
            )

        features = extract_features(sequence, strict_validation=False).reshape(1, -1)

        with self._lock:
            if self._model is None:
                return PredictionResult(
                    status=STATUS_MODEL_NOT_TRAINED,
                    activity="Model Not Trained",
                    confidence=0.0,
                    person_id=person_id,
                    reason="Model unavailable.",
                )
            expected_dim = getattr(self._model, "n_features_in_", None)
            if expected_dim is not None and int(expected_dim) != features.shape[1]:
                return PredictionResult(
                    status=STATUS_MODEL_NOT_TRAINED,
                    activity="Model Incompatible",
                    confidence=0.0,
                    person_id=person_id,
                    reason=(
                        f"Model expects {expected_dim} features, got {features.shape[1]}. "
                        "Retrain the model."
                    ),
                )
            try:
                probs_arr = self._model.predict_proba(features)[0]
            except Exception as exc:
                return PredictionResult(
                    status=STATUS_UNCERTAIN,
                    activity="Uncertain",
                    confidence=0.0,
                    person_id=person_id,
                    reason=f"Inference error: {exc}",
                )
            classes = [str(c) for c in getattr(self._model, "classes_", self._classes)]

        prob_map = {cls: float(p) for cls, p in zip(classes, probs_arr)}
        best_idx = int(np.argmax(probs_arr))
        raw_label = classes[best_idx]
        raw_conf = float(probs_arr[best_idx])

        if smoother is not None:
            status, final_label, final_conf, smoothed_probs = smoother.update(
                raw_label=raw_label,
                raw_confidence=raw_conf,
                probabilities=prob_map,
            )
            reason_msg = (
                f"Confidence {final_conf:.0%} below threshold {smoother.confidence_threshold:.0%}"
                if status == STATUS_UNCERTAIN
                else "OK"
            )
            return PredictionResult(
                status=status,
                activity=final_label,
                confidence=final_conf,
                probabilities=smoothed_probs,
                person_id=person_id,
                frames_collected=SEQUENCE_LENGTH,
                frames_required=SEQUENCE_LENGTH,
                reason=reason_msg,
            )

        if raw_conf < self.confidence_threshold:
            return PredictionResult(
                status=STATUS_UNCERTAIN,
                activity="Uncertain",
                confidence=raw_conf,
                probabilities=prob_map,
                person_id=person_id,
                frames_collected=SEQUENCE_LENGTH,
                frames_required=SEQUENCE_LENGTH,
                reason=f"Confidence {raw_conf:.0%} below threshold {self.confidence_threshold:.0%}",
            )

        return PredictionResult(
            status=STATUS_PREDICTED,
            activity=raw_label,
            confidence=raw_conf,
            probabilities=prob_map,
            person_id=person_id,
            frames_collected=SEQUENCE_LENGTH,
            frames_required=SEQUENCE_LENGTH,
            reason="OK",
        )

    @staticmethod
    def no_person_result() -> PredictionResult:
        return PredictionResult(
            status=STATUS_NO_PERSON,
            activity="No Detection",
            confidence=0.0,
            person_id=0,
            frames_collected=0,
            frames_required=SEQUENCE_LENGTH,
            reason="No person detected in frame",
        )

    @staticmethod
    def low_visibility_result(reason: str, person_id: int = 1) -> PredictionResult:
        return PredictionResult(
            status=STATUS_LOW_VISIBILITY,
            activity="Low Visibility",
            confidence=0.0,
            person_id=person_id,
            frames_collected=0,
            frames_required=SEQUENCE_LENGTH,
            reason=reason,
        )

    @staticmethod
    def buffering_result(frames_collected: int, person_id: int = 1) -> PredictionResult:
        return PredictionResult(
            status=STATUS_BUFFERING,
            activity="Buffering...",
            confidence=0.0,
            person_id=person_id,
            frames_collected=frames_collected,
            frames_required=SEQUENCE_LENGTH,
            reason=f"Collecting pose sequence ({frames_collected}/{SEQUENCE_LENGTH} frames)",
        )
