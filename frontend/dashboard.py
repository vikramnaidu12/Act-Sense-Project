"""Main Streamlit dashboard controller with WebRTC streaming, dataset collection, and training."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import av
import cv2
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from computer_vision.webcam import WebcamCapture
from frontend.components import (
    _plotly_dark_layout,
    render_analytics_charts,
    render_header,
    render_kpi_cards,
    render_prediction_panel,
)
from frontend.styles import inject_styles
from machine_learning.predict import ActivityPredictor
from machine_learning.train_model import train_activity_model
from services.camera_service import CameraPipelineService
from utils.config import (
    ACTIVITIES,
    ACTIVITY_COLORS,
    AppConfig,
    EVALUATION_REPORT_PATH,
    SEQUENCE_LENGTH,
)
from utils.helpers import load_json

SIDEBAR_PAGES = (
    "Dashboard",
    "Live Detection",
    "Activity History",
    "Analytics",
    "Dataset Information",
    "Model Information",
    "Settings",
)


@st.cache_resource
def get_pipeline_service() -> CameraPipelineService:
    """Initialize and reuse the CV + ML pipeline across Streamlit reruns."""
    return CameraPipelineService(config=AppConfig())


def _make_video_frame_callback(pipeline: CameraPipelineService):
    """Create a thread-safe video_frame_callback bound to the cached pipeline."""

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        output = pipeline.process_bgr_frame(bgr, draw_hud=True)
        return av.VideoFrame.from_ndarray(output.annotated_frame, format="bgr24")

    return video_frame_callback


def _render_live_telemetry(pipeline: CameraPipelineService, kpi_placeholder: Any, right_col: Any) -> None:
    """Render live KPI cards and right-side prediction panel from the latest pipeline snapshot."""
    snapshot = pipeline.get_latest_snapshot()
    pred = snapshot.primary_prediction if snapshot else ActivityPredictor.no_person_result()
    fps = snapshot.fps if snapshot else 0.0
    total_detected = snapshot.total_detected_frames if snapshot else 0
    vis_ok = snapshot.is_body_visible if snapshot else False
    vis_reason = snapshot.visibility_reason if snapshot else "Awaiting camera feed"
    summary = pipeline.analytics.get_summary()

    with kpi_placeholder.container():
        render_kpi_cards(
            prediction=pred,
            fps=fps,
            total_detected_frames=total_detected,
        )

    with right_col:
        render_prediction_panel(
            prediction=pred,
            visibility_ok=vis_ok,
            visibility_reason=vis_reason,
            recent_segments=summary["recent_segments"],
        )


def _init_session_state() -> None:
    if "config" not in st.session_state:
        st.session_state.config = AppConfig()
    if "camera_mode" not in st.session_state:
        st.session_state.camera_mode = "WebRTC (Browser Stream)"
    if "webrtc_active" not in st.session_state:
        st.session_state.webrtc_active = False
    if "opencv_active" not in st.session_state:
        st.session_state.opencv_active = False
    if "auto_refresh" not in st.session_state:
        st.session_state.auto_refresh = True


def _render_live_camera_and_prediction(
    pipeline: CameraPipelineService,
    kpi_placeholder: Any,
    show_analytics_below: bool = False,
) -> None:
    """Render left webcam stream + controls and right prediction telemetry."""
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="panel-card"><div class="panel-heading"><span>Live Camera Feed</span></div>', unsafe_allow_html=True)

        mode_options = ["WebRTC (Browser Stream)", "Local OpenCV Webcam", "Upload Video Clip"]
        mode = st.radio(
            "Video Input Mode",
            options=mode_options,
            index=mode_options.index(st.session_state.camera_mode) if st.session_state.camera_mode in mode_options else 0,
            horizontal=True,
            key="camera_mode_radio",
        )
        st.session_state.camera_mode = mode

        if mode == "WebRTC (Browser Stream)":
            btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1.3])
            with btn_col1:
                if st.button("Start Camera", type="primary", width="stretch", key="start_webrtc_btn"):
                    st.session_state.webrtc_active = True
                    st.session_state.opencv_active = False
            with btn_col2:
                if st.button("Stop Camera", width="stretch", key="stop_webrtc_btn"):
                    st.session_state.webrtc_active = False
                    pipeline.reset_stream_state()
            with btn_col3:
                st.session_state.auto_refresh = st.checkbox(
                    "Live UI Sync",
                    value=st.session_state.auto_refresh,
                    help="Automatically updates telemetry cards while WebRTC is streaming.",
                )

            if st.session_state.webrtc_active:
                ctx = webrtc_streamer(
                    key="actsense-webrtc",
                    mode=WebRtcMode.SENDRECV,
                    desired_playing_state=True,
                    video_frame_callback=_make_video_frame_callback(pipeline),
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
                is_playing = bool(ctx and ctx.state.playing)
                if not is_playing:
                    st.caption("Grant browser camera permission or click START in the video widget if prompted.")
            else:
                st.info("Camera is on standby. Click **Start Camera** to initialize the live WebRTC stream.")
        elif mode == "Local OpenCV Webcam":
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("Start Camera", type="primary", width="stretch", key="start_ocv_btn"):
                    st.session_state.opencv_active = True
                    st.session_state.webrtc_active = False
            with btn_col2:
                if st.button("Stop Camera", width="stretch", key="stop_ocv_btn"):
                    st.session_state.opencv_active = False
                    pipeline.reset_stream_state()

            frame_placeholder = st.empty()
            if st.session_state.opencv_active:
                _run_opencv_loop(pipeline, frame_placeholder, kpi_placeholder, right_col)
            else:
                frame_placeholder.info("Local OpenCV webcam is stopped. Click **Start Camera** to begin.")
        else:
            st.session_state.webrtc_active = False
            st.session_state.opencv_active = False
            _render_video_upload_panel(pipeline)

        st.markdown("</div>", unsafe_allow_html=True)

    # Render live telemetry fragment for WebRTC or standby mode (OpenCV loop updates placeholders directly)
    if mode != "Local OpenCV Webcam" or not st.session_state.opencv_active:
        refresh_interval: Optional[float] = (
            0.8 if (mode == "WebRTC (Browser Stream)" and st.session_state.webrtc_active and st.session_state.auto_refresh) else None
        )

        @st.fragment(run_every=refresh_interval)
        def _telemetry_fragment() -> None:
            _render_live_telemetry(pipeline, kpi_placeholder=kpi_placeholder, right_col=right_col)

        _telemetry_fragment()

    if show_analytics_below:
        st.markdown("---")
        st.subheader("Session Analytics")
        analytics_interval: Optional[float] = (
            2.0 if (mode == "WebRTC (Browser Stream)" and st.session_state.webrtc_active and st.session_state.auto_refresh) else None
        )

        @st.fragment(run_every=analytics_interval)
        def _analytics_fragment() -> None:
            render_analytics_charts(pipeline.analytics)

        _analytics_fragment()


def _run_opencv_loop(
    pipeline: CameraPipelineService,
    frame_placeholder: Any,
    kpi_placeholder: Any,
    right_col: Any,
) -> None:
    """Run direct OpenCV capture loop inside Streamlit with deterministic cleanup."""
    cfg: AppConfig = st.session_state.config
    cam = WebcamCapture(
        camera_index=cfg.camera_index,
        width=cfg.frame_width,
        height=cfg.frame_height,
        target_fps=cfg.target_fps,
    )
    if not cam.start():
        st.error(cam.last_error or "Failed to open OpenCV webcam.")
        st.session_state.opencv_active = False
        _render_live_telemetry(pipeline, kpi_placeholder=kpi_placeholder, right_col=right_col)
        return

    right_placeholder = right_col.empty()
    try:
        while st.session_state.opencv_active:
            ok, bgr_frame = cam.read()
            if not ok or bgr_frame is None:
                if cam.last_error:
                    st.warning(cam.last_error)
                    st.session_state.opencv_active = False
                    break
                time.sleep(0.02)
                continue

            output = pipeline.process_bgr_frame(bgr_frame, draw_hud=True)
            rgb_frame = cv2.cvtColor(output.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", width="stretch")

            with kpi_placeholder.container():
                render_kpi_cards(
                    prediction=output.primary_prediction,
                    fps=output.fps,
                    total_detected_frames=output.total_detected_frames,
                )

            summary = pipeline.analytics.get_summary()
            with right_placeholder.container():
                render_prediction_panel(
                    prediction=output.primary_prediction,
                    visibility_ok=output.is_body_visible,
                    visibility_reason=output.visibility_reason,
                    recent_segments=summary["recent_segments"],
                )
            time.sleep(0.01)
    finally:
        cam.release()


def _render_video_upload_panel(pipeline: CameraPipelineService) -> None:
    """Allow uploading a recorded video clip for offline pose + activity inference."""
    uploaded = st.file_uploader(
        "Upload Video Clip (.mp4, .avi, .mov, .mkv)",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_clip_uploader",
    )
    max_frames = st.slider(
        "Max Frames to Analyze",
        min_value=60,
        max_value=900,
        value=300,
        step=30,
        key="video_clip_max_frames",
    )

    if uploaded is not None and st.button("Analyze Video Clip", type="primary", width="stretch", key="analyze_clip_btn"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        tmp_in = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            tmp_in.write(uploaded.getbuffer())
            tmp_in.close()

            prog = st.progress(0.0, text="Processing video frames...")

            def _on_progress(done: int, total: int) -> None:
                prog.progress(min(1.0, done / float(max(1, total))), text=f"Analyzed {done}/{total} frames")

            result = pipeline.process_video_file(
                video_path=tmp_in.name,
                max_frames=int(max_frames),
                progress_callback=_on_progress,
            )
            prog.empty()

            # Clean up any previous annotated clip temp file
            old_out = st.session_state.get("uploaded_video_result", {}).get("output_video_path")
            if old_out and os.path.exists(old_out):
                try:
                    os.remove(old_out)
                except OSError:
                    pass

            st.session_state.uploaded_video_result = result
            st.success(
                f"Processed {result['processed_frames']} frames "
                f"({result['detected_frames']} with detected poses) at "
                f"{result['avg_processing_fps']:.1f} FPS."
            )
        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")
        finally:
            if os.path.exists(tmp_in.name):
                try:
                    os.remove(tmp_in.name)
                except OSError:
                    pass

    last_res = st.session_state.get("uploaded_video_result")
    if last_res and last_res.get("output_video_path") and os.path.exists(last_res["output_video_path"]):
        st.video(last_res["output_video_path"])
        counts = last_res.get("activity_counts") or {}
        if counts:
            st.caption("Clip predictions: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    elif uploaded is None:
        st.info("Upload a short video clip containing a full-body view to run pose estimation and activity prediction.")


def _render_activity_history_page(pipeline: CameraPipelineService) -> None:
    st.subheader("Activity History & Session Export")
    summary = pipeline.analytics.get_summary()
    segments_df = pipeline.analytics.get_segments_dataframe()
    events_df = pipeline.analytics.get_events_dataframe()

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.download_button(
            label="Export History CSV",
            data=pipeline.analytics.export_csv_bytes(),
            file_name="actsense_activity_history.csv",
            mime="text/csv",
            disabled=events_df.empty,
            width="stretch",
        )
    with c2:
        if st.button("Reset Session History", width="stretch"):
            pipeline.analytics.reset()
            st.success("Session history cleared.")
            st.rerun()
    with c3:
        st.caption(
            f"Recorded {summary['total_predictions']} predictions across "
            f"{summary['total_segments']} continuous activity episodes "
            f"({summary['activity_transitions']} transitions)."
        )

    st.markdown("##### Continuous Activity Episodes")
    if segments_df.empty:
        st.info("No activity episodes recorded yet.")
    else:
        st.dataframe(segments_df.iloc[::-1], width="stretch", hide_index=True)

    st.markdown("##### Timestamped Prediction Log")
    if events_df.empty:
        st.caption("No frame predictions logged yet.")
    else:
        display_df = events_df.drop(columns=["datetime"], errors="ignore").iloc[::-1].head(250)
        st.dataframe(display_df, width="stretch", hide_index=True)


def _render_dataset_page(pipeline: CameraPipelineService) -> None:
    st.subheader("Dataset Information & Sequence Collection")
    manager = pipeline.activity_service.dataset_manager
    stats = manager.get_dataset_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sequences", str(stats["total_samples"]))
    c2.metric("Populated Classes", f"{stats['populated_classes']}/{len(ACTIVITIES)}")
    c3.metric("Unique Subjects", str(len(stats["unique_subjects"])))
    c4.metric(
        "Mean Pose Visibility",
        f"{stats['avg_visibility'] * 100:.1f}%" if stats["total_samples"] > 0 else "—",
    )

    if stats["total_samples"] == 0:
        st.warning(
            "No labeled pose sequences exist in `machine_learning/data/` yet. "
            "Use the recorder below (while streaming the webcam) or the CLI tool "
            "`python -m machine_learning.collect_data --label Standing --samples 15` to collect real sequences."
        )
    elif stats["is_prototype_only"]:
        st.info(
            "Current dataset is small/prototype-scale. Collect at least 15–30 sequences per activity "
            "across multiple subjects for reliable generalization."
        )

    # Class distribution chart
    dist_df = pd.DataFrame(
        [{"Activity": act, "Sequences": stats["class_counts"].get(act, 0)} for act in ACTIVITIES]
    )
    fig_cls = px.bar(
        dist_df,
        x="Activity",
        y="Sequences",
        text="Sequences",
        color="Activity",
        color_discrete_map=ACTIVITY_COLORS,
    )
    fig_cls.update_traces(textposition="outside")
    fig_cls.update_layout(showlegend=False)
    _plotly_dark_layout(fig_cls, "Class Distribution (30-Frame Sequences)", height=290)
    st.plotly_chart(fig_cls, width="stretch")

    st.markdown("---")
    st.markdown("##### Live Webcam Sequence Recorder")
    st.caption(
        "1) Start the camera on **Dashboard** or **Live Detection** (or below via WebRTC). "
        "2) Select the target activity and subject ID, then click **Start Recording**. "
        "Each sequence validates full-body visibility across 30 consecutive frames before saving."
    )

    rec_col1, rec_col2, rec_col3, rec_col4 = st.columns(4)
    with rec_col1:
        rec_label = st.selectbox("Activity Label", options=list(ACTIVITIES))
    with rec_col2:
        rec_subject = st.text_input("Subject Identifier", value="subject_01")
    with rec_col3:
        rec_count = st.number_input("Sequences to Record", min_value=1, max_value=100, value=10, step=1)
    with rec_col4:
        rec_countdown = st.number_input("Countdown (s)", min_value=0, max_value=10, value=3, step=1)

    rec_state = pipeline.activity_service.get_recording_state()
    rec_interval: Optional[float] = 0.8 if rec_state.active else None

    @st.fragment(run_every=rec_interval)
    def _recording_status_fragment() -> None:
        live_rec = pipeline.activity_service.get_recording_state()
        b1, b2, b3 = st.columns([1, 1, 2])
        with b1:
            if st.button("Start Recording", type="primary", disabled=live_rec.active, width="stretch"):
                pipeline.activity_service.start_recording(
                    label=rec_label,
                    target_samples=int(rec_count),
                    subject_id=rec_subject,
                    countdown_seconds=float(rec_countdown),
                )
                st.rerun()
        with b2:
            if st.button("Stop Recording", disabled=not live_rec.active, width="stretch"):
                pipeline.activity_service.stop_recording()
                st.rerun()
        with b3:
            st.info(
                f"Recorder: **{live_rec.last_message}** | "
                f"Saved: {live_rec.saved_samples}/{live_rec.target_samples} | "
                f"Frame buffer: {live_rec.current_frames}/{SEQUENCE_LENGTH}"
            )

    _recording_status_fragment()

    enable_dataset_cam = st.checkbox(
        "Enable Recorder Camera Stream",
        value=False,
        key="enable_dataset_cam_checkbox",
    )
    if enable_dataset_cam:
        webrtc_streamer(
            key="actsense-dataset-webrtc",
            mode=WebRtcMode.SENDRECV,
            desired_playing_state=True,
            video_frame_callback=_make_video_frame_callback(pipeline),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    st.markdown("---")
    st.markdown("##### Manage Recorded Samples")
    filter_opt = st.selectbox("Filter by Activity", options=["All", *ACTIVITIES], key="sample_filter_select")
    sample_rows = manager.list_samples(label=None if filter_opt == "All" else filter_opt)
    if not sample_rows:
        st.caption("No saved sequence files match the current filter.")
    else:
        display_rows = [
            {
                "Filename": r["filename"],
                "Activity": r["label"],
                "Subject": r["subject_id"],
                "Visibility": f"{r['visibility_score'] * 100:.1f}%",
                "Timestamp": r["timestamp"],
            }
            for r in reversed(sample_rows)
        ]
        st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            sample_options = {r["filename"]: r["path"] for r in reversed(sample_rows)}
            selected_name = st.selectbox("Select Sample to Delete", options=list(sample_options.keys()), key="del_sample_select")
            if st.button("Delete Selected Sample", width="stretch", key="del_sample_btn"):
                if manager.delete_sample(sample_options[selected_name]):
                    st.success(f"Deleted `{selected_name}`.")
                    st.rerun()
                else:
                    st.error("Unable to delete selected sample.")

        with m_col2:
            if filter_opt != "All":
                confirm_clear = st.checkbox(f"Confirm deleting all '{filter_opt}' sequences", key="confirm_clear_cls")
                if st.button(f"Clear All '{filter_opt}' Samples", disabled=not confirm_clear, width="stretch", key="clear_cls_btn"):
                    removed = manager.clear_class(filter_opt)
                    st.success(f"Removed {removed} '{filter_opt}' sequences.")
                    st.rerun()


def _render_model_page(pipeline: CameraPipelineService) -> None:
    st.subheader("Model Information, Training & Evaluation")
    predictor = pipeline.predictor
    stats = pipeline.activity_service.dataset_manager.get_dataset_stats()

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.2, 1])
    with top_c1:
        if predictor.is_trained:
            meta = predictor.metadata
            st.success(
                f"Loaded **{meta.get('model_type', 'RandomForestClassifier')}** "
                f"trained on **{meta.get('total_training_samples', 0)}** sequences "
                f"({meta.get('num_extracted_features', 0)} temporal features)."
            )
        else:
            st.warning(predictor.load_error or "No trained model found on disk.")
    with top_c2:
        st.caption(
            f"Dataset readiness: **{stats['total_samples']}** sequences across "
            f"**{stats['populated_classes']}** classes."
        )
        if predictor.is_trained:
            st.caption(f"Validation: `{predictor.metadata.get('validation_strategy', 'N/A')}`")
    with top_c3:
        if st.button("Train / Retrain Model", type="primary", disabled=not stats["can_train"], width="stretch"):
            with st.spinner("Extracting temporal features and training Random Forest classifier..."):
                try:
                    train_activity_model()
                    pipeline.reload_model()
                    st.success("Model trained, evaluated, and reloaded into live pipeline.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    report = load_json(EVALUATION_REPORT_PATH)
    if not report or "metrics" not in report:
        st.info("No evaluation report available yet. Collect labeled sequences and click **Train / Retrain Model**.")
        return

    metrics = report["metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    m2.metric("Macro Precision", f"{metrics['macro_precision'] * 100:.1f}%")
    m3.metric("Macro Recall", f"{metrics['macro_recall'] * 100:.1f}%")
    m4.metric("Macro F1-Score", f"{metrics['macro_f1'] * 100:.1f}%")

    if report.get("is_prototype_dataset"):
        st.warning(
            "Evaluation was run on a small/prototype dataset. Treat these metrics as preliminary "
            "until more multi-subject sequences are collected."
        )

    ev_col1, ev_col2 = st.columns(2)
    with ev_col1:
        labels = metrics["labels"]
        cm = metrics["confusion_matrix"]
        fig_cm = ff.create_annotated_heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Blues",
            showscale=True,
        )
        fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        _plotly_dark_layout(fig_cm, "Confusion Matrix (Held-Out Split)", height=340)
        st.plotly_chart(fig_cm, width="stretch")

    with ev_col2:
        per_class_rows = [
            {
                "Activity": cls_name,
                "Precision": round(vals["precision"], 3),
                "Recall": round(vals["recall"], 3),
                "F1-Score": round(vals["f1_score"], 3),
                "Support": vals["support"],
            }
            for cls_name, vals in metrics.get("per_class", {}).items()
        ]
        st.markdown("##### Per-Class Performance")
        st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

        cv_comp = report.get("cv_baseline_comparison", {})
        if cv_comp:
            st.markdown("##### Cross-Validation Model Comparison")
            comp_rows = [
                {
                    "Model": model_name,
                    "CV Macro F1": f"{vals['cv_f1_macro_mean']:.3f} ± {vals['cv_f1_macro_std']:.3f}",
                    "Folds": vals["cv_folds"],
                }
                for model_name, vals in cv_comp.items()
            ]
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    top_feats = predictor.metadata.get("top_features", [])
    if top_feats:
        tf_df = pd.DataFrame(top_feats)
        fig_imp = px.bar(
            tf_df.iloc[::-1],
            x="importance",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#6366F1"],
        )
        _plotly_dark_layout(fig_imp, "Top 15 Most Informative Kinematic Features", height=360)
        st.plotly_chart(fig_imp, width="stretch")


def _render_settings_page(pipeline: CameraPipelineService) -> None:
    st.subheader("System & Pipeline Settings")
    cfg: AppConfig = st.session_state.config

    with st.form("actsense_settings_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### Computer Vision & Camera")
            cam_idx = st.number_input("OpenCV Camera Index", min_value=0, max_value=5, value=cfg.camera_index)
            frame_width = st.selectbox("Processing Width (px)", [480, 640, 800, 960], index=[480, 640, 800, 960].index(cfg.frame_width) if cfg.frame_width in [480, 640, 800, 960] else 1)
            frame_skip = st.slider("Frame Skip (1 = process every frame)", 1, 4, cfg.frame_skip)
            max_poses = st.slider("Max Tracked People", 1, 4, cfg.max_num_poses)
            min_det_conf = st.slider("Pose Detection Confidence", 0.2, 0.9, cfg.min_pose_detection_confidence, 0.05)
            lm_alpha = st.slider("Landmark Smoothing Alpha (higher = less lag)", 0.2, 1.0, cfg.landmark_smoothing_alpha, 0.05)

        with col2:
            st.markdown("##### Machine Learning & Smoothing")
            conf_thresh = st.slider("Min Prediction Confidence Threshold", 0.30, 0.90, cfg.confidence_threshold, 0.05)
            smooth_win = st.slider("Temporal Voting Window (predictions)", 1, 15, cfg.prediction_smoothing_window)
            min_cons = st.slider("Consensus Votes to Switch Activity", 1, 15, min(cfg.prediction_min_consensus, smooth_win))
            pred_stride = st.slider("Classifier Stride (frames)", 1, 6, cfg.prediction_stride)
            min_req_vis = st.slider("Min Required Core Body Ratio", 0.50, 1.0, cfg.min_required_visible_ratio, 0.05)

        submitted = st.form_submit_button("Apply Settings", type="primary")
        if submitted:
            updated = AppConfig(
                camera_index=int(cam_idx),
                frame_width=int(frame_width),
                frame_height=int(round(frame_width * 0.75)),
                frame_skip=int(frame_skip),
                max_num_poses=int(max_poses),
                min_pose_detection_confidence=float(min_det_conf),
                min_pose_presence_confidence=float(min_det_conf),
                min_tracking_confidence=float(min_det_conf),
                min_required_visible_ratio=float(min_req_vis),
                landmark_smoothing_alpha=float(lm_alpha),
                confidence_threshold=float(conf_thresh),
                prediction_smoothing_window=int(smooth_win),
                prediction_min_consensus=min(int(min_cons), int(smooth_win)),
                prediction_stride=int(pred_stride),
            )
            st.session_state.config = updated
            pipeline.apply_config(updated)
            st.success("Configuration updated.")


def run_dashboard() -> None:
    """Render the complete ActSense AI Streamlit application."""
    inject_styles()
    _init_session_state()
    pipeline = get_pipeline_service()

    with st.sidebar:
        st.markdown("### ActSense Navigation")
        page = st.radio(
            "Navigation",
            options=list(SIDEBAR_PAGES),
            label_visibility="collapsed",
        )
        st.markdown("---")
        stats = pipeline.activity_service.dataset_manager.get_dataset_stats()
        st.caption(f"Supported Activities: {', '.join(ACTIVITIES)}")
        st.caption(f"Dataset Sequences: {stats['total_samples']}")
        st.caption(f"Model Status: {'Trained' if pipeline.predictor.is_trained else 'Untrained'}")

    snapshot = pipeline.get_latest_snapshot()
    camera_active = bool(st.session_state.webrtc_active or st.session_state.opencv_active)
    body_visible = bool(snapshot.is_body_visible) if snapshot else False

    render_header(
        model_trained=pipeline.predictor.is_trained,
        camera_active=camera_active,
        body_visible=body_visible,
    )

    kpi_placeholder = None
    if page in ("Dashboard", "Live Detection"):
        kpi_placeholder = st.empty()
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    if page == "Dashboard":
        _render_live_camera_and_prediction(pipeline, kpi_placeholder=kpi_placeholder, show_analytics_below=True)
    elif page == "Live Detection":
        _render_live_camera_and_prediction(pipeline, kpi_placeholder=kpi_placeholder, show_analytics_below=False)
    elif page == "Activity History":
        _render_activity_history_page(pipeline)
    elif page == "Analytics":
        st.subheader("Activity Analytics")
        render_analytics_charts(pipeline.analytics)
    elif page == "Dataset Information":
        _render_dataset_page(pipeline)
    elif page == "Model Information":
        _render_model_page(pipeline)
    elif page == "Settings":
        _render_settings_page(pipeline)
