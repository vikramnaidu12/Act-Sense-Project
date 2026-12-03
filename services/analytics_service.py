"""Session-based activity history and analytics calculations."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from machine_learning.predict import PredictionResult
from utils.config import ACTIVITIES, STATUS_PREDICTED


@dataclass
class PredictionEvent:
    """Single timestamped activity prediction observation."""

    timestamp: float
    iso_time: str
    activity: str
    confidence: float
    person_id: int
    status: str


@dataclass
class ActivitySegment:
    """Continuous episode of a single predicted activity for a person."""

    activity: str
    person_id: int
    start_time: float
    end_time: float
    start_iso: str
    end_iso: str
    duration_seconds: float
    frame_count: int
    avg_confidence: float


class SessionAnalytics:
    """Thread-safe analytics tracker for live activity segments, transitions, and CSV export."""

    def __init__(self, max_segment_gap_seconds: float = 2.5, max_events: int = 5000) -> None:
        self.max_segment_gap_seconds = float(max_segment_gap_seconds)
        self.max_events = int(max_events)
        self._lock = threading.Lock()
        self._session_start: float = time.time()
        self._events: List[PredictionEvent] = []
        self._segments: List[ActivitySegment] = []
        self._active_segment_by_person: Dict[int, ActivitySegment] = {}
        self._last_confirmed_activity_by_person: Dict[int, str] = {}
        self._transitions: int = 0

    def reset(self) -> None:
        """Clear all recorded session analytics."""
        with self._lock:
            self._session_start = time.time()
            self._events.clear()
            self._segments.clear()
            self._active_segment_by_person.clear()
            self._last_confirmed_activity_by_person.clear()
            self._transitions = 0

    def record_prediction(
        self,
        prediction: PredictionResult,
        timestamp: Optional[float] = None,
    ) -> None:
        """Record a genuine activity prediction and update continuous activity segments."""
        if prediction.status != STATUS_PREDICTED or prediction.activity not in ACTIVITIES:
            return

        now = float(timestamp if timestamp is not None else time.time())
        iso_now = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()

        event = PredictionEvent(
            timestamp=now,
            iso_time=iso_now,
            activity=prediction.activity,
            confidence=float(prediction.confidence),
            person_id=int(prediction.person_id),
            status=prediction.status,
        )

        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_events:
                self._events = self._events[-self.max_events :]

            pid = event.person_id
            prev_activity = self._last_confirmed_activity_by_person.get(pid)
            if prev_activity is not None and prev_activity != event.activity:
                self._transitions += 1
            self._last_confirmed_activity_by_person[pid] = event.activity

            active = self._active_segment_by_person.get(pid)
            if (
                active is not None
                and active.activity == event.activity
                and (now - active.end_time) <= self.max_segment_gap_seconds
            ):
                delta = max(0.0, now - active.end_time)
                total_frames = active.frame_count + 1
                active.avg_confidence = (
                    (active.avg_confidence * active.frame_count) + event.confidence
                ) / float(total_frames)
                active.frame_count = total_frames
                active.end_time = now
                active.end_iso = iso_now
                active.duration_seconds += delta
            else:
                # Start a new activity episode; give initial tiny quantum (0.0s, updated on next frame)
                new_seg = ActivitySegment(
                    activity=event.activity,
                    person_id=pid,
                    start_time=now,
                    end_time=now,
                    start_iso=iso_now,
                    end_iso=iso_now,
                    duration_seconds=0.0,
                    frame_count=1,
                    avg_confidence=event.confidence,
                )
                self._segments.append(new_seg)
                self._active_segment_by_person[pid] = new_seg

    def get_summary(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Compute session summary metrics from genuine recorded events and segments."""
        current_time = float(now if now is not None else time.time())
        with self._lock:
            session_duration = max(0.0, current_time - self._session_start)
            durations: Dict[str, float] = {act: 0.0 for act in ACTIVITIES}
            segment_counts: Dict[str, int] = {act: 0 for act in ACTIVITIES}
            frame_counts: Dict[str, int] = {act: 0 for act in ACTIVITIES}

            for seg in self._segments:
                # If a single-frame segment occurred, approximate frame span as 0.1s minimum for display only if >1 frame
                durations[seg.activity] = durations.get(seg.activity, 0.0) + seg.duration_seconds
                segment_counts[seg.activity] = segment_counts.get(seg.activity, 0) + 1

            for ev in self._events:
                frame_counts[ev.activity] = frame_counts.get(ev.activity, 0) + 1

            total_detection_duration = float(sum(durations.values()))
            avg_confidence = (
                float(sum(ev.confidence for ev in self._events) / len(self._events))
                if self._events
                else 0.0
            )
            recent_segments = [replace(seg) for seg in reversed(self._segments[-15:])]

            return {
                "session_duration_seconds": session_duration,
                "total_detection_duration_seconds": total_detection_duration,
                "total_predictions": len(self._events),
                "total_segments": len(self._segments),
                "activity_transitions": self._transitions,
                "average_confidence": avg_confidence,
                "activity_durations": durations,
                "segment_counts": segment_counts,
                "frame_counts": frame_counts,
                "recent_segments": recent_segments,
            }

    def get_events_dataframe(self) -> pd.DataFrame:
        """Return recorded prediction events as a pandas DataFrame."""
        with self._lock:
            if not self._events:
                return pd.DataFrame(
                    columns=["timestamp", "iso_time", "activity", "confidence", "person_id", "status"]
                )
            rows = [
                {
                    "timestamp": ev.timestamp,
                    "iso_time": ev.iso_time,
                    "activity": ev.activity,
                    "confidence": ev.confidence,
                    "person_id": ev.person_id,
                    "status": ev.status,
                }
                for ev in self._events
            ]
        df = pd.DataFrame(rows)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        return df

    def get_segments_dataframe(self) -> pd.DataFrame:
        """Return continuous activity episodes as a pandas DataFrame."""
        with self._lock:
            if not self._segments:
                return pd.DataFrame(
                    columns=[
                        "activity",
                        "person_id",
                        "start_iso",
                        "end_iso",
                        "duration_seconds",
                        "frame_count",
                        "avg_confidence",
                    ]
                )
            rows = [
                {
                    "activity": seg.activity,
                    "person_id": seg.person_id,
                    "start_iso": seg.start_iso,
                    "end_iso": seg.end_iso,
                    "duration_seconds": round(seg.duration_seconds, 2),
                    "frame_count": seg.frame_count,
                    "avg_confidence": round(seg.avg_confidence, 4),
                }
                for seg in self._segments
            ]
        return pd.DataFrame(rows)

    def export_csv_bytes(self) -> bytes:
        """Export recorded activity prediction history as UTF-8 CSV bytes."""
        df = self.get_events_dataframe()
        if "datetime" in df.columns:
            df = df.drop(columns=["datetime"])
        return df.to_csv(index=False).encode("utf-8")
