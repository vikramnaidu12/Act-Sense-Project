"""Lightweight multi-person centroid tracker with per-person landmark smoothing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from computer_vision.pose_detection import LandmarkSmoother, PoseDetectionResult


@dataclass
class TrackedPerson:
    """Represents a tracked individual across frames."""

    person_id: int
    center: Tuple[float, float]
    bbox: Tuple[float, float, float, float]
    frames_missing: int = 0
    smoother: LandmarkSmoother = field(default_factory=lambda: LandmarkSmoother(alpha=0.55))


class PersonTracker:
    """Assigns stable person IDs across frames and applies per-person smoothing."""

    def __init__(
        self,
        max_tracks: int = 3,
        max_distance: float = 0.25,
        max_missing_frames: int = 12,
        smoothing_alpha: float = 0.55,
    ) -> None:
        self.max_tracks = max(1, int(max_tracks))
        self.max_distance = float(max_distance)
        self.max_missing_frames = int(max_missing_frames)
        self.smoothing_alpha = float(smoothing_alpha)
        self._next_id: int = 1
        self._tracks: Dict[int, TrackedPerson] = {}

    def reset(self) -> None:
        """Clear all active tracks."""
        self._tracks.clear()
        self._next_id = 1

    @property
    def active_ids(self) -> List[int]:
        """Return currently tracked person IDs."""
        return sorted(self._tracks.keys())

    def update(
        self,
        detections: List[PoseDetectionResult],
    ) -> List[Tuple[int, PoseDetectionResult]]:
        """Match detections to existing tracks, smooth landmarks, and return (person_id, result)."""
        if not detections:
            self._age_unmatched_tracks(matched_ids=set())
            return []

        unmatched_det_indices = set(range(len(detections)))
        matched_pairs: List[Tuple[int, int]] = []
        matched_track_ids = set()

        # Build pairwise distances between active tracks and detections
        candidates: List[Tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_idx, det in enumerate(detections):
                dist = math.hypot(
                    track.center[0] - det.center[0],
                    track.center[1] - det.center[1],
                )
                if dist <= self.max_distance:
                    candidates.append((dist, track_id, det_idx))

        candidates.sort(key=lambda item: item[0])
        for _, track_id, det_idx in candidates:
            if track_id in matched_track_ids or det_idx not in unmatched_det_indices:
                continue
            matched_pairs.append((track_id, det_idx))
            matched_track_ids.add(track_id)
            unmatched_det_indices.remove(det_idx)

        self._age_unmatched_tracks(matched_ids=matched_track_ids)

        # Register new tracks for unmatched detections up to max_tracks
        for det_idx in sorted(unmatched_det_indices):
            if len(self._tracks) >= self.max_tracks:
                break
            det = detections[det_idx]
            pid = self._next_id
            self._next_id += 1
            self._tracks[pid] = TrackedPerson(
                person_id=pid,
                center=det.center,
                bbox=det.bbox,
                frames_missing=0,
                smoother=LandmarkSmoother(alpha=self.smoothing_alpha),
            )
            matched_pairs.append((pid, det_idx))

        # Apply per-person smoothing and update track positions
        output: List[Tuple[int, PoseDetectionResult]] = []
        for pid, det_idx in matched_pairs:
            det = detections[det_idx]
            track = self._tracks[pid]
            track.center = det.center
            track.bbox = det.bbox
            track.frames_missing = 0
            smoothed = track.smoother.update(det.raw_landmarks)
            updated_det = PoseDetectionResult(
                landmarks=smoothed,
                raw_landmarks=det.raw_landmarks,
                bbox=det.bbox,
                center=det.center,
                is_body_visible=det.is_body_visible,
                visible_required_count=det.visible_required_count,
                total_required_count=det.total_required_count,
                overall_visibility=det.overall_visibility,
                visibility_reason=det.visibility_reason,
            )
            output.append((pid, updated_det))

        output.sort(key=lambda item: item[0])
        return output

    def _age_unmatched_tracks(self, matched_ids: set[int]) -> None:
        expired: List[int] = []
        for pid, track in self._tracks.items():
            if pid not in matched_ids:
                track.frames_missing += 1
                if track.frames_missing > self.max_missing_frames:
                    expired.append(pid)
        for pid in expired:
            del self._tracks[pid]
