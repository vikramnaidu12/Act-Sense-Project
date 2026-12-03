"""Dataset management and interactive webcam sequence collection for ActSense AI."""

from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from machine_learning.feature_extraction import normalize_sequence_shape, validate_sequence
from utils.config import ACTIVITIES, DATASET_SCHEMA_VERSION, ML_DATA_DIR, SEQUENCE_LENGTH
from utils.helpers import sanitize_identifier, utc_now_iso


class SequenceDatasetManager:
    """Manages versioned, labeled 30-frame pose sequences stored on disk."""

    def __init__(self, data_dir: Path = ML_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._stats_cache_key: Optional[Tuple[int, float]] = None
        self._stats_cache: Optional[Dict[str, Any]] = None

    def _invalidate_cache(self) -> None:
        self._stats_cache_key = None
        self._stats_cache = None

    def save_sequence(
        self,
        sequence: np.ndarray,
        label: str,
        subject_id: str = "subject_01",
    ) -> Path:
        """Validate and save a single labeled 30-frame sequence as a compressed .npz file."""
        if label not in ACTIVITIES:
            raise ValueError(f"Unsupported activity label '{label}'. Must be one of {ACTIVITIES}.")

        seq = normalize_sequence_shape(sequence)
        is_valid, reason, mean_vis = validate_sequence(seq)
        if not is_valid:
            raise ValueError(f"Cannot save invalid sequence: {reason}")

        safe_subject = sanitize_identifier(subject_id, fallback="subject_01")
        label_dir = self.data_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)

        timestamp = utc_now_iso()
        sample_id = f"{label.lower()}_{safe_subject}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_path = label_dir / f"{sample_id}.npz"

        np.savez_compressed(
            out_path,
            sequence=seq.astype(np.float32),
            label=np.array(label),
            subject_id=np.array(safe_subject),
            timestamp=np.array(timestamp),
            visibility_score=np.array(float(mean_vis), dtype=np.float32),
            schema_version=np.array(DATASET_SCHEMA_VERSION),
        )
        self._invalidate_cache()
        return out_path

    def iter_sample_files(self) -> List[Path]:
        """Return sorted list of all .npz sequence files across activity folders."""
        files: List[Path] = []
        for activity in ACTIVITIES:
            act_dir = self.data_dir / activity
            if act_dir.exists():
                files.extend(sorted(act_dir.glob("*.npz")))
        return files

    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Load all valid sequences, labels, subject IDs, and per-sample metadata."""
        sequences: List[np.ndarray] = []
        labels: List[str] = []
        subjects: List[str] = []
        records: List[Dict[str, Any]] = []

        for file_path in self.iter_sample_files():
            try:
                with np.load(file_path, allow_pickle=False) as data:
                    schema = str(data["schema_version"].item()) if "schema_version" in data else "unknown"
                    if schema != DATASET_SCHEMA_VERSION:
                        continue
                    seq = normalize_sequence_shape(data["sequence"])
                    label = str(data["label"].item())
                    if label not in ACTIVITIES:
                        continue
                    is_valid, _, mean_vis = validate_sequence(seq)
                    if not is_valid:
                        continue
                    subject_id = str(data["subject_id"].item()) if "subject_id" in data else "unknown"
                    ts = str(data["timestamp"].item()) if "timestamp" in data else ""

                    sequences.append(seq)
                    labels.append(label)
                    subjects.append(subject_id)
                    records.append(
                        {
                            "path": str(file_path),
                            "label": label,
                            "subject_id": subject_id,
                            "timestamp": ts,
                            "visibility_score": float(mean_vis),
                        }
                    )
            except Exception:
                continue

        if not sequences:
            return (
                np.empty((0, SEQUENCE_LENGTH, 33, 4), dtype=np.float32),
                np.empty((0,), dtype=object),
                np.empty((0,), dtype=object),
                [],
            )

        return (
            np.stack(sequences, axis=0).astype(np.float32),
            np.asarray(labels, dtype=object),
            np.asarray(subjects, dtype=object),
            records,
        )

    def get_dataset_stats(self) -> Dict[str, Any]:
        """Compute dataset counts, class distribution, subject diversity, and readiness."""
        sample_files = self.iter_sample_files()
        latest_mtime = max((f.stat().st_mtime for f in sample_files), default=0.0)
        cache_key = (len(sample_files), latest_mtime)
        if self._stats_cache_key == cache_key and self._stats_cache is not None:
            return dict(self._stats_cache)

        X_seq, y, subjects, records = self.load_dataset()
        class_counts: Dict[str, int] = {act: 0 for act in ACTIVITIES}
        for label in y:
            class_counts[str(label)] = class_counts.get(str(label), 0) + 1

        unique_subjects = sorted({str(s) for s in subjects}) if len(subjects) > 0 else []
        subject_counts: Dict[str, int] = {}
        for s in subjects:
            key = str(s)
            subject_counts[key] = subject_counts.get(key, 0) + 1

        vis_scores = [float(r["visibility_score"]) for r in records]
        avg_visibility = float(np.mean(vis_scores)) if vis_scores else 0.0

        populated_classes = [c for c in class_counts.values() if c > 0]
        min_class_count = min(populated_classes) if populated_classes else 0
        num_populated_classes = len(populated_classes)
        total_samples = int(len(X_seq))

        can_train = num_populated_classes >= 2 and min_class_count >= 2
        is_prototype_only = total_samples < 100 or min_class_count < 15

        stats = {
            "total_samples": total_samples,
            "class_counts": class_counts,
            "populated_classes": num_populated_classes,
            "min_class_count": min_class_count,
            "unique_subjects": unique_subjects,
            "subject_counts": subject_counts,
            "avg_visibility": avg_visibility,
            "can_train": can_train,
            "is_prototype_only": is_prototype_only,
            "schema_version": DATASET_SCHEMA_VERSION,
            "data_dir": str(self.data_dir),
        }
        self._stats_cache_key = cache_key
        self._stats_cache = stats
        return dict(stats)

    def list_samples(self, label: Optional[str] = None) -> List[Dict[str, Any]]:
        """List metadata for saved sequences, optionally filtered by activity label."""
        files = (
            sorted((self.data_dir / label).glob("*.npz"))
            if (label is not None and label in ACTIVITIES and (self.data_dir / label).exists())
            else self.iter_sample_files()
        )
        rows: List[Dict[str, Any]] = []
        for file_path in files:
            try:
                with np.load(file_path, allow_pickle=False) as data:
                    lbl = str(data["label"].item()) if "label" in data else file_path.parent.name
                    subj = str(data["subject_id"].item()) if "subject_id" in data else "unknown"
                    ts = str(data["timestamp"].item()) if "timestamp" in data else ""
                    vis = float(data["visibility_score"].item()) if "visibility_score" in data else 0.0
                    schema = str(data["schema_version"].item()) if "schema_version" in data else "unknown"
                rows.append(
                    {
                        "filename": file_path.name,
                        "path": str(file_path),
                        "label": lbl,
                        "subject_id": subj,
                        "timestamp": ts,
                        "visibility_score": vis,
                        "schema_version": schema,
                    }
                )
            except Exception:
                continue
        return rows

    def delete_sample(self, file_path: Path | str) -> bool:
        """Delete a single .npz sample file safely if it resides inside self.data_dir."""
        target = Path(file_path).resolve()
        root = self.data_dir.resolve()
        if not target.is_relative_to(root) or target.suffix != ".npz" or not target.exists():
            return False
        target.unlink()
        self._invalidate_cache()
        return True

    def clear_class(self, label: str) -> int:
        """Delete all .npz sample files for a given activity label and return deleted count."""
        if label not in ACTIVITIES:
            raise ValueError(f"Unsupported activity label '{label}'.")
        class_dir = self.data_dir / label
        if not class_dir.exists():
            return 0
        deleted = 0
        for file_path in class_dir.glob("*.npz"):
            file_path.unlink()
            deleted += 1
        self._invalidate_cache()
        return deleted


def run_cli_collection(
    label: str,
    num_samples: int = 10,
    subject_id: str = "subject_01",
    camera_index: int = 0,
    countdown_seconds: int = 3,
) -> None:
    """Interactive OpenCV CLI tool to record labeled 30-frame pose sequences from webcam."""
    from computer_vision.pose_detection import PoseDetector
    from computer_vision.webcam import WebcamCapture

    if label not in ACTIVITIES:
        raise ValueError(f"Invalid label '{label}'. Choose from {ACTIVITIES}.")

    manager = SequenceDatasetManager()
    detector = PoseDetector(num_poses=1)
    saved = 0

    print(f"[ActSense] Preparing to collect {num_samples} sequences for '{label}' (subject='{subject_id}').")
    print(f"[ActSense] Stand so your full body is visible. Starting in {countdown_seconds}s... Press 'q' to quit.")

    try:
        with WebcamCapture(camera_index=camera_index) as cam:
            start_time = time.time()
            buffer: List[np.ndarray] = []

            while saved < num_samples:
                ok, frame = cam.read()
                if not ok or frame is None:
                    continue

                detections = detector.detect(frame)
                display = detector.draw_skeleton(frame, detections)
                elapsed = time.time() - start_time

                if elapsed < countdown_seconds:
                    remaining = int(np.ceil(countdown_seconds - elapsed))
                    status_text = f"Get ready ({label}): {remaining}s"
                elif not detections:
                    buffer.clear()
                    status_text = "No person detected — step into view"
                elif not detections[0].is_body_visible:
                    buffer.clear()
                    status_text = detections[0].visibility_reason
                else:
                    buffer.append(detections[0].landmarks.copy())
                    status_text = f"Recording {label}: sample {saved + 1}/{num_samples} ({len(buffer)}/{SEQUENCE_LENGTH})"
                    if len(buffer) == SEQUENCE_LENGTH:
                        seq_arr = np.stack(buffer, axis=0)
                        try:
                            out_path = manager.save_sequence(seq_arr, label=label, subject_id=subject_id)
                            saved += 1
                            print(f"[ActSense] Saved {saved}/{num_samples}: {out_path.name}")
                        except ValueError as exc:
                            print(f"[ActSense] Skipped invalid sequence: {exc}")
                        buffer.clear()
                        time.sleep(0.35)

                cv2.putText(display, status_text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 248, 255), 2)
                cv2.imshow("ActSense Data Collection (Press 'q' to quit)", display)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        detector.close()
        cv2.destroyAllWindows()
    print(f"[ActSense] Finished. Saved {saved} sequences for '{label}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labeled pose sequences for ActSense AI.")
    parser.add_argument("--label", required=True, choices=list(ACTIVITIES), help="Activity label to record.")
    parser.add_argument("--samples", type=int, default=10, help="Number of 30-frame sequences to record.")
    parser.add_argument("--subject", type=str, default="subject_01", help="Subject identifier for subject-independent splits.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--countdown", type=int, default=3, help="Countdown seconds before recording.")
    args = parser.parse_args()

    run_cli_collection(
        label=args.label,
        num_samples=args.samples,
        subject_id=args.subject,
        camera_index=args.camera,
        countdown_seconds=args.countdown,
    )


if __name__ == "__main__":
    main()
