"""Tests for model loading, training, evaluation, prediction smoothing, and missing-pose safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from computer_vision.pose_detection import PoseDetectionResult
from machine_learning.collect_data import SequenceDatasetManager
from machine_learning.predict import ActivityPredictor, PredictionSmoother
from machine_learning.train_model import train_activity_model
from services.activity_service import ActivityService
from services.analytics_service import SessionAnalytics
from tests.test_feature_extraction import make_pose_sequence
from utils.config import (
    ACTIVITIES,
    STATUS_LOW_VISIBILITY,
    STATUS_MODEL_NOT_TRAINED,
    STATUS_PREDICTED,
    STATUS_UNCERTAIN,
)


def test_untrained_model_does_not_fabricate_predictions(tmp_path: Path) -> None:
    predictor = ActivityPredictor(
        model_path=tmp_path / "missing_model.joblib",
        metadata_path=tmp_path / "missing_meta.json",
    )
    assert not predictor.is_trained
    seq = make_pose_sequence("Standing")
    res = predictor.predict_sequence(seq)
    assert res.status == STATUS_MODEL_NOT_TRAINED
    assert res.confidence == 0.0


def test_train_evaluate_load_and_predict_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    model_path = tmp_path / "models" / "activity_classifier.joblib"
    meta_path = tmp_path / "models" / "model_metadata.json"
    report_path = tmp_path / "models" / "evaluation_report.json"

    manager = SequenceDatasetManager(data_dir=data_dir)
    rng = np.random.default_rng(42)

    # Save deterministic multi-subject sequences in tmp_path only
    for subj in ("subj_a", "subj_b", "subj_c"):
        for act in ACTIVITIES:
            for _ in range(3):
                base = make_pose_sequence(act)
                noise = rng.normal(0.0, 0.004, size=(30, 33, 3)).astype(np.float32)
                noisy = base.copy()
                noisy[:, :, :3] += noise
                manager.save_sequence(noisy, label=act, subject_id=subj)

    stats = manager.get_dataset_stats()
    assert stats["total_samples"] == len(ACTIVITIES) * 9
    assert stats["can_train"]

    result = train_activity_model(
        data_dir=data_dir,
        model_path=model_path,
        metadata_path=meta_path,
        report_path=report_path,
        compare_baselines=True,
    )
    assert Path(result["model_path"]).exists()
    assert result["evaluation"]["metrics"]["accuracy"] >= 0.80

    predictor = ActivityPredictor(
        model_path=model_path,
        metadata_path=meta_path,
        confidence_threshold=0.45,
    )
    assert predictor.is_trained

    for act in ACTIVITIES:
        pred = predictor.predict_sequence(make_pose_sequence(act))
        assert pred.status == STATUS_PREDICTED
        assert pred.activity == act
        assert pred.confidence >= 0.45


def test_prediction_smoother_prevents_single_frame_flip_and_enforces_threshold() -> None:
    smoother = PredictionSmoother(window_size=5, min_consensus=3, confidence_threshold=0.55)
    probs_stand = {"Standing": 0.85, "Walking": 0.15}
    probs_walk = {"Standing": 0.15, "Walking": 0.85}

    for _ in range(3):
        status, act, _, _ = smoother.update("Standing", 0.85, probs_stand)
        assert status == STATUS_PREDICTED
        assert act == "Standing"

    # A single noisy frame should not flip the confirmed Standing activity
    status_noisy, act_noisy, _, _ = smoother.update("Walking", 0.85, probs_walk)
    assert status_noisy == STATUS_PREDICTED
    assert act_noisy == "Standing"

    # Low-confidence predictions must surface UNCERTAIN
    low_smoother = PredictionSmoother(window_size=3, min_consensus=2, confidence_threshold=0.70)
    st_low, act_low, _, _ = low_smoother.update("Standing", 0.40, {"Standing": 0.40, "Sitting": 0.35, "Walking": 0.25})
    assert st_low == STATUS_UNCERTAIN
    assert act_low == "Uncertain"


def test_missing_or_partial_pose_never_predicts_standing(tmp_path: Path) -> None:
    predictor = ActivityPredictor(
        model_path=tmp_path / "none.joblib",
        metadata_path=tmp_path / "none.json",
    )
    service = ActivityService(
        predictor=predictor,
        dataset_manager=SequenceDatasetManager(data_dir=tmp_path / "data"),
    )

    partial_lm = np.zeros((33, 4), dtype=np.float32)
    partial_det = PoseDetectionResult(
        landmarks=partial_lm,
        raw_landmarks=partial_lm,
        bbox=(0.0, 0.0, 0.1, 0.1),
        center=(0.05, 0.05),
        is_body_visible=False,
        visible_required_count=0,
        total_required_count=8,
        overall_visibility=0.0,
        visibility_reason="Lower body out of frame",
    )
    out = service.process_tracked_poses([(1, partial_det)])
    assert out[1].status == STATUS_LOW_VISIBILITY
    assert out[1].activity != "Standing"


def test_activity_service_stride_does_not_duplicate_analytics_and_cache_updates(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    model_path = tmp_path / "models" / "activity_classifier.joblib"
    meta_path = tmp_path / "models" / "model_metadata.json"
    report_path = tmp_path / "models" / "evaluation_report.json"

    manager = SequenceDatasetManager(data_dir=data_dir)
    assert manager.get_dataset_stats()["total_samples"] == 0

    for subj in ("s1", "s2"):
        for act in ("Standing", "Jumping"):
            for _ in range(3):
                manager.save_sequence(make_pose_sequence(act), label=act, subject_id=subj)

    # Cache must immediately reflect newly saved sequences
    assert manager.get_dataset_stats()["total_samples"] == 12

    train_activity_model(
        data_dir=data_dir,
        model_path=model_path,
        metadata_path=meta_path,
        report_path=report_path,
        compare_baselines=False,
    )

    predictor = ActivityPredictor(model_path=model_path, metadata_path=meta_path, confidence_threshold=0.45)
    analytics = SessionAnalytics()
    service = ActivityService(
        predictor=predictor,
        dataset_manager=manager,
        confidence_threshold=0.45,
        smoothing_window=3,
        min_consensus=2,
        prediction_stride=3,
    )

    stand_seq = make_pose_sequence("Standing")
    # Feed 35 frames: first 29 buffer, then frames 30..35 run inference only on stride multiples
    for i in range(35):
        lm = stand_seq[i % 30]
        det = PoseDetectionResult(
            landmarks=lm,
            raw_landmarks=lm,
            bbox=(0.4, 0.2, 0.6, 0.9),
            center=(0.5, 0.55),
            is_body_visible=True,
            visible_required_count=8,
            total_required_count=8,
            overall_visibility=0.95,
            visibility_reason="Full body visible",
        )
        service.process_tracked_poses([(1, det)], analytics=analytics)

    summary = analytics.get_summary()
    # Frames 30..35 => 6 ready frames with stride=3 => only 2 fresh inferences (count=3 and count=6)
    assert summary["total_predictions"] == 2
    assert summary["frame_counts"]["Standing"] == 2


def test_dataset_sample_management_and_recording_countdown(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manager = SequenceDatasetManager(data_dir=data_dir)

    p1 = manager.save_sequence(make_pose_sequence("Standing"), label="Standing", subject_id="u1")
    p2 = manager.save_sequence(make_pose_sequence("Sitting"), label="Sitting", subject_id="u1")
    assert len(manager.list_samples()) == 2
    assert len(manager.list_samples(label="Standing")) == 1

    # Refuse deleting files outside data_dir
    outside_file = tmp_path / "outside.npz"
    outside_file.write_bytes(b"test")
    assert not manager.delete_sample(outside_file)
    assert outside_file.exists()

    # Delete valid sample and clear class
    assert manager.delete_sample(p1)
    assert manager.get_dataset_stats()["total_samples"] == 1
    assert manager.clear_class("Sitting") == 1
    assert not p2.exists()
    assert manager.get_dataset_stats()["total_samples"] == 0

    # Verify countdown prevents premature frame capture and 0s countdown saves full 30 frames
    predictor = ActivityPredictor(model_path=tmp_path / "missing.joblib", metadata_path=tmp_path / "missing.json")
    service = ActivityService(predictor=predictor, dataset_manager=manager)
    stand_seq = make_pose_sequence("Standing")
    det = PoseDetectionResult(
        landmarks=stand_seq[0],
        raw_landmarks=stand_seq[0],
        bbox=(0.4, 0.2, 0.6, 0.9),
        center=(0.5, 0.55),
        is_body_visible=True,
        visible_required_count=8,
        total_required_count=8,
        overall_visibility=0.95,
        visibility_reason="Full body visible",
    )

    service.start_recording(label="Standing", target_samples=1, subject_id="u2", countdown_seconds=5.0)
    service.process_tracked_poses([(1, det)])
    state_cd = service.get_recording_state()
    assert state_cd.active
    assert state_cd.countdown_remaining > 0.0
    assert state_cd.current_frames == 0

    service.stop_recording()
    service.start_recording(label="Standing", target_samples=1, subject_id="u2", countdown_seconds=0.0)
    for i in range(30):
        lm = stand_seq[i]
        d = PoseDetectionResult(
            landmarks=lm,
            raw_landmarks=lm,
            bbox=(0.4, 0.2, 0.6, 0.9),
            center=(0.5, 0.55),
            is_body_visible=True,
            visible_required_count=8,
            total_required_count=8,
            overall_visibility=0.95,
            visibility_reason="Full body visible",
        )
        service.process_tracked_poses([(1, d)])

    done_state = service.get_recording_state()
    assert not done_state.active
    assert done_state.saved_samples == 1
    assert manager.get_dataset_stats()["total_samples"] == 1
