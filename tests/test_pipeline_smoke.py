"""Integration smoke tests for module imports and CameraPipelineService."""

from __future__ import annotations

import importlib
from pathlib import Path

import av
import numpy as np

from services.camera_service import CameraPipelineService
from utils.config import AppConfig, POSE_LANDMARKER_MODEL_PATH, STATUS_NO_PERSON


def test_all_project_modules_import_cleanly() -> None:
    modules = (
        "utils.config",
        "utils.helpers",
        "computer_vision.webcam",
        "computer_vision.pose_detection",
        "computer_vision.tracking",
        "machine_learning.feature_extraction",
        "machine_learning.collect_data",
        "machine_learning.evaluate_model",
        "machine_learning.train_model",
        "machine_learning.predict",
        "services.analytics_service",
        "services.activity_service",
        "services.camera_service",
        "frontend.styles",
        "frontend.components",
        "frontend.dashboard",
    )
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


def test_camera_pipeline_service_processes_frame_and_cleans_up(
    shared_pipeline: CameraPipelineService,
) -> None:
    shared_pipeline.reset_stream_state()
    hd_blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    out1 = shared_pipeline.process_bgr_frame(hd_blank, draw_hud=True)
    out2 = shared_pipeline.process_bgr_frame(hd_blank, draw_hud=True)  # skipped frame
    assert out1.annotated_frame.shape == (360, 640, 3)
    assert out2.annotated_frame.shape == (360, 640, 3)
    assert out2.total_frames >= 2
    assert out2.person_count == 0
    assert out2.primary_prediction.status == STATUS_NO_PERSON

    # Updating pure-Python visibility/smoothing config must preserve detector cleanly
    shared_pipeline.apply_config(AppConfig(frame_width=640, frame_skip=1, landmark_smoothing_alpha=0.7))
    assert shared_pipeline.pose_detector._landmarker is not None

    shared_pipeline.reset_stream_state()
    assert shared_pipeline.get_latest_snapshot() is None


def test_process_video_file_renders_h264_output_and_recording_hud(
    shared_pipeline: CameraPipelineService,
    tmp_path: Path,
) -> None:
    src_video = tmp_path / "sample_clip.mp4"
    out_video = tmp_path / "annotated_clip.mp4"

    with av.open(str(src_video), mode="w") as container:
        codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
        stream = container.add_stream(codec, rate=15)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(12):
            vf = av.VideoFrame.from_ndarray(blank, format="bgr24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    shared_pipeline.apply_config(AppConfig(frame_width=640, frame_skip=1))
    shared_pipeline.activity_service.start_recording(
        label="Standing",
        target_samples=1,
        subject_id="test_subj",
        countdown_seconds=2.0,
    )
    hud_out = shared_pipeline.process_bgr_frame(np.zeros((240, 320, 3), dtype=np.uint8), draw_hud=True)
    assert hud_out.annotated_frame.shape == (240, 320, 3)
    shared_pipeline.activity_service.stop_recording()

    result = shared_pipeline.process_video_file(
        video_path=src_video,
        output_path=out_video,
        max_frames=12,
    )
    assert result["processed_frames"] == 12
    assert out_video.exists()
    assert out_video.stat().st_size > 0
