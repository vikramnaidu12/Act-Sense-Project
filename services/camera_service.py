"""Real-time camera frame processing pipeline connecting CV, ML, and analytics."""

from __future__ import annotations

import math
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

import av
import cv2
import numpy as np

from computer_vision.pose_detection import PoseDetector
from computer_vision.tracking import PersonTracker
from machine_learning.predict import ActivityPredictor, PredictionResult
from services.activity_service import ActivityService, RecordingState
from services.analytics_service import SessionAnalytics
from utils.config import AppConfig, SEQUENCE_LENGTH, STATUS_NO_PERSON


@dataclass
class FrameProcessingOutput:
    """Result returned for each processed camera frame."""

    annotated_frame: np.ndarray
    predictions: Dict[int, PredictionResult] = field(default_factory=dict)
    primary_prediction: PredictionResult = field(default_factory=ActivityPredictor.no_person_result)
    fps: float = 0.0
    total_frames: int = 0
    total_detected_frames: int = 0
    person_count: int = 0
    is_body_visible: bool = False
    visibility_reason: str = "No person detected"


class CameraPipelineService:
    """Coordinates PoseDetector, PersonTracker, ActivityService, and SessionAnalytics."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self._lock = threading.Lock()

        self.pose_detector = PoseDetector(
            num_poses=self.config.max_num_poses,
            min_pose_detection_confidence=self.config.min_pose_detection_confidence,
            min_pose_presence_confidence=self.config.min_pose_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            min_landmark_visibility=self.config.min_landmark_visibility,
            min_required_visible_ratio=self.config.min_required_visible_ratio,
            min_overall_visible_ratio=self.config.min_overall_visible_ratio,
            smoothing_alpha=self.config.landmark_smoothing_alpha,
            auto_download_model=True,
        )
        self.tracker = PersonTracker(
            max_tracks=self.config.max_num_poses,
            smoothing_alpha=self.config.landmark_smoothing_alpha,
        )
        self.predictor = ActivityPredictor(confidence_threshold=self.config.confidence_threshold)
        self.analytics = SessionAnalytics()
        self.activity_service = ActivityService(
            predictor=self.predictor,
            confidence_threshold=self.config.confidence_threshold,
            smoothing_window=self.config.prediction_smoothing_window,
            min_consensus=self.config.prediction_min_consensus,
            prediction_stride=self.config.prediction_stride,
        )

        self._frame_times: Deque[float] = deque(maxlen=30)
        self._total_frames: int = 0
        self._total_detected_frames: int = 0
        self._last_output: Optional[FrameProcessingOutput] = None
        self._last_tracked: list = []

    def apply_config(self, new_config: AppConfig) -> None:
        """Apply updated runtime configuration, recreating PoseDetector only if detector params changed."""
        with self._lock:
            detector_options_changed = (
                new_config.max_num_poses != self.config.max_num_poses
                or new_config.min_pose_detection_confidence != self.config.min_pose_detection_confidence
                or new_config.min_pose_presence_confidence != self.config.min_pose_presence_confidence
                or new_config.min_tracking_confidence != self.config.min_tracking_confidence
            )
            self.config = new_config

            if detector_options_changed:
                self.pose_detector.close()
                self.pose_detector = PoseDetector(
                    num_poses=new_config.max_num_poses,
                    min_pose_detection_confidence=new_config.min_pose_detection_confidence,
                    min_pose_presence_confidence=new_config.min_pose_presence_confidence,
                    min_tracking_confidence=new_config.min_tracking_confidence,
                    min_landmark_visibility=new_config.min_landmark_visibility,
                    min_required_visible_ratio=new_config.min_required_visible_ratio,
                    min_overall_visible_ratio=new_config.min_overall_visible_ratio,
                    smoothing_alpha=new_config.landmark_smoothing_alpha,
                    auto_download_model=True,
                )
                self.tracker = PersonTracker(
                    max_tracks=new_config.max_num_poses,
                    smoothing_alpha=new_config.landmark_smoothing_alpha,
                )
                self.activity_service.reset_buffers()
            else:
                # Update pure-Python visibility and smoothing thresholds in-place without recreating LiteRT
                self.pose_detector.min_landmark_visibility = float(new_config.min_landmark_visibility)
                self.pose_detector.min_required_visible_ratio = float(new_config.min_required_visible_ratio)
                self.pose_detector.min_overall_visible_ratio = float(new_config.min_overall_visible_ratio)
                self.pose_detector.smoothing_alpha = float(new_config.landmark_smoothing_alpha)
                self.tracker.smoothing_alpha = float(new_config.landmark_smoothing_alpha)

            self.activity_service.configure(
                confidence_threshold=new_config.confidence_threshold,
                smoothing_window=new_config.prediction_smoothing_window,
                min_consensus=new_config.prediction_min_consensus,
                prediction_stride=new_config.prediction_stride,
            )

    def reload_model(self) -> bool:
        """Reload trained activity classifier from disk."""
        ok = self.predictor.reload()
        self.activity_service.reset_buffers()
        return ok

    def get_latest_snapshot(self) -> Optional[FrameProcessingOutput]:
        """Return latest frame processing metrics (without frame copy overhead)."""
        with self._lock:
            return self._last_output

    def reset_stream_state(self) -> None:
        """Reset transient live stream metrics/buffers when stopping camera (preserves session analytics)."""
        with self._lock:
            self._frame_times.clear()
            self._last_output = None
            self._last_tracked = []
            self.tracker.reset()
        self.activity_service.reset_buffers()

    def _compute_fps(self) -> float:
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 1e-6:
            return 0.0
        return float((len(self._frame_times) - 1) / elapsed)

    def process_bgr_frame(self, bgr_frame: np.ndarray, draw_hud: bool = True) -> FrameProcessingOutput:
        """Process a single BGR frame end-to-end: pose -> track -> ML -> overlay."""
        if bgr_frame is None or bgr_frame.size == 0:
            return FrameProcessingOutput(annotated_frame=np.zeros((480, 640, 3), dtype=np.uint8))

        # Resize frame consistently before skip/inference so WebRTC encoder dimensions stay fixed
        proc_frame = bgr_frame
        h, w = bgr_frame.shape[:2]
        if w > self.config.frame_width:
            scale = self.config.frame_width / float(w)
            proc_frame = cv2.resize(
                bgr_frame,
                (self.config.frame_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        with self._lock:
            self._total_frames += 1
            frame_idx = self._total_frames
            fps = self._compute_fps()
            skip = max(1, int(self.config.frame_skip))
            prev = self._last_output
            prev_tracked = list(self._last_tracked)
            detected_total = self._total_detected_frames

        # Optional frame skip for slower laptops (keeps skeleton & resolution consistent)
        if skip > 1 and (frame_idx % skip != 0) and prev is not None:
            label_map = {
                pid: (
                    f"{pred.activity} ({pred.confidence:.0%})"
                    if pred.status == "PREDICTED"
                    else pred.activity
                )
                for pid, pred in prev.predictions.items()
            }
            annotated = self.pose_detector.draw_skeleton(
                proc_frame,
                [det for _, det in prev_tracked],
                person_ids=[pid for pid, _ in prev_tracked],
                activity_labels=label_map,
            )
            if draw_hud:
                self._draw_hud(annotated, prev.primary_prediction, fps)
            return FrameProcessingOutput(
                annotated_frame=annotated,
                predictions=prev.predictions,
                primary_prediction=prev.primary_prediction,
                fps=fps,
                total_frames=frame_idx,
                total_detected_frames=detected_total,
                person_count=prev.person_count,
                is_body_visible=prev.is_body_visible,
                visibility_reason=prev.visibility_reason,
            )

        detections = self.pose_detector.detect(proc_frame, apply_default_smoothing=False)
        tracked = self.tracker.update(detections)
        predictions = self.activity_service.process_tracked_poses(
            tracked_poses=tracked,
            analytics=self.analytics,
        )

        with self._lock:
            if tracked:
                self._total_detected_frames += 1
            detected_total = self._total_detected_frames
            self._last_tracked = list(tracked)

        if tracked:
            primary_pid, primary_det = tracked[0]
            primary_pred = predictions.get(primary_pid, ActivityPredictor.no_person_result())
            is_visible = primary_det.is_body_visible
            vis_reason = primary_det.visibility_reason
        else:
            primary_pred = ActivityPredictor.no_person_result()
            is_visible = False
            vis_reason = "No person detected in frame"

        label_map = {
            pid: (
                f"{pred.activity} ({pred.confidence:.0%})"
                if pred.status == "PREDICTED"
                else pred.activity
            )
            for pid, pred in predictions.items()
        }
        annotated = self.pose_detector.draw_skeleton(
            proc_frame,
            [det for _, det in tracked],
            person_ids=[pid for pid, _ in tracked],
            activity_labels=label_map,
        )

        if draw_hud:
            self._draw_hud(annotated, primary_pred, fps)
            rec_state = self.activity_service.get_recording_state()
            if rec_state.active:
                self._draw_recording_overlay(annotated, rec_state)

        output = FrameProcessingOutput(
            annotated_frame=annotated,
            predictions=predictions,
            primary_prediction=primary_pred,
            fps=fps,
            total_frames=frame_idx,
            total_detected_frames=detected_total,
            person_count=len(tracked),
            is_body_visible=is_visible,
            visibility_reason=vis_reason,
        )
        with self._lock:
            self._last_output = output
        return output

    @staticmethod
    def _draw_hud(frame: np.ndarray, prediction: PredictionResult, fps: float) -> None:
        """Draw a subtle top-left telemetry pill inside the video feed."""
        status_text = (
            f"{prediction.activity}  {prediction.confidence:.0%}"
            if prediction.status == "PREDICTED"
            else prediction.activity
        )
        if prediction.status == STATUS_NO_PERSON:
            status_text = "No Detection"
        hud_text = f"{status_text}  |  {fps:.1f} FPS"
        (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (10, 10), (tw + 26, th + 24), (11, 15, 25), -1)
        cv2.rectangle(frame, (10, 10), (tw + 26, th + 24), (59, 130, 246), 1)
        cv2.putText(
            frame,
            hud_text,
            (18, th + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_recording_overlay(frame: np.ndarray, rec_state: RecordingState) -> None:
        """Draw high-visibility countdown or REC sequence progress onto the video frame."""
        h, w = frame.shape[:2]
        if rec_state.countdown_remaining > 0.0:
            sec = int(math.ceil(rec_state.countdown_remaining))
            banner = f"GET READY ({rec_state.label}) : {sec}"
            (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cx = max(16, (w - tw) // 2)
            cy = max(60, h // 2)
            cv2.rectangle(frame, (cx - 18, cy - th - 16), (cx + tw + 18, cy + 16), (11, 15, 25), -1)
            cv2.rectangle(frame, (cx - 18, cy - th - 16), (cx + tw + 18, cy + 16), (245, 158, 11), 2)
            cv2.putText(
                frame,
                banner,
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (251, 191, 36),
                2,
                cv2.LINE_AA,
            )
            return

        rec_text = (
            f"REC {rec_state.label} | {rec_state.saved_samples}/{rec_state.target_samples} seq "
            f"| {rec_state.current_frames}/{SEQUENCE_LENGTH}"
        )
        (tw, th), _ = cv2.getTextSize(rec_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        x1 = max(10, w - tw - 44)
        y1 = 10
        x2 = w - 10
        y2 = th + 30
        cv2.rectangle(frame, (x1, y1), (x2, y2), (17, 24, 39), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (239, 68, 68), 1)
        cv2.circle(frame, (x1 + 14, y1 + (th + 14) // 2), 5, (68, 68, 239), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            rec_text,
            (x1 + 26, y1 + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        # Progress bar at bottom of REC badge
        frac = min(1.0, max(0.0, rec_state.current_frames / float(SEQUENCE_LENGTH)))
        bar_w = int((x2 - x1 - 8) * frac)
        cv2.rectangle(frame, (x1 + 4, y2 - 6), (x2 - 4, y2 - 3), (30, 41, 59), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (x1 + 4, y2 - 6), (x1 + 4 + bar_w, y2 - 3), (239, 68, 68), -1)

    def process_video_file(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        max_frames: int = 450,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Process an uploaded video clip sequentially and render a browser-playable H.264 MP4."""
        src = Path(video_path)
        if not src.exists():
            raise FileNotFoundError(f"Video file not found: '{src}'")

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video file '{src.name}'.")

        self.reset_stream_state()

        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        out_fps = int(round(src_fps)) if 5.0 <= src_fps <= 60.0 else 24
        target_limit = max_frames if total_src_frames <= 0 else min(max_frames, total_src_frames)

        if output_path is None:
            tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            out_file = Path(tmp_out.name)
            tmp_out.close()
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        container = None
        stream = None
        processed = 0
        detected = 0
        activity_counts: Dict[str, int] = {}
        t_start = time.perf_counter()

        try:
            while processed < max_frames:
                ok, bgr_frame = cap.read()
                if not ok or bgr_frame is None:
                    break

                out = self.process_bgr_frame(bgr_frame, draw_hud=True)
                ann = out.annotated_frame
                # H.264 yuv420p requires even width and height
                eh = ann.shape[0] & ~1
                ew = ann.shape[1] & ~1
                if eh <= 0 or ew <= 0:
                    continue
                if ann.shape[0] != eh or ann.shape[1] != ew:
                    ann = ann[:eh, :ew]

                if container is None:
                    container = av.open(str(out_file), mode="w")
                    codec_name = "libx264" if "libx264" in av.codecs_available else "mpeg4"
                    stream = container.add_stream(codec_name, rate=out_fps)
                    stream.width = ew
                    stream.height = eh
                    stream.pix_fmt = "yuv420p"

                video_frame = av.VideoFrame.from_ndarray(ann, format="bgr24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)

                processed += 1
                if out.person_count > 0:
                    detected += 1
                if out.primary_prediction.status == "PREDICTED":
                    act = out.primary_prediction.activity
                    activity_counts[act] = activity_counts.get(act, 0) + 1

                if progress_callback is not None and target_limit > 0:
                    progress_callback(processed, target_limit)

            if stream is not None and container is not None:
                for packet in stream.encode():
                    container.mux(packet)
        finally:
            cap.release()
            if container is not None:
                container.close()

        elapsed = max(1e-6, time.perf_counter() - t_start)
        return {
            "processed_frames": processed,
            "detected_frames": detected,
            "source_fps": src_fps,
            "avg_processing_fps": float(processed / elapsed),
            "output_video_path": str(out_file),
            "activity_counts": activity_counts,
        }

    def close(self) -> None:
        """Release underlying CV resources."""
        with self._lock:
            self.pose_detector.close()
