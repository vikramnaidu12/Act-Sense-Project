# ActSense AI — Real-Time Human Activity Recognition System

ActSense AI is a modular, real-time **Human Activity Recognition (HAR)** application built for standard Windows laptops using OpenCV, MediaPipe Pose Landmarker, scikit-learn, and Streamlit (`streamlit-webrtc`). It detects 33 3D body landmarks from live webcam video, extracts temporal kinematic features across 30-frame sliding windows, classifies activities (`Standing`, `Sitting`, `Walking`, `Running`, `Jumping`), and surfaces live predictions and session analytics on a dark-themed dashboard.

---

## Problem Statement

Many prototype activity recognition projects suffer from critical reliability gaps:
- Relying on static single-frame snapshots (`st.camera_input`) rather than continuous video streams.
- Treating missing or partially occluded poses as valid `Standing` predictions.
- Feeding raw, unnormalized screen coordinates directly to classifiers, causing accuracy to collapse whenever a user moves closer to, farther from, or across the camera frame.
- Displaying unstable single-frame flicker or fabricated placeholder metrics when no model is trained.

ActSense AI solves these issues with an end-to-end, leak-free, stateful pipeline that explicitly handles visibility, body-relative normalization, temporal smoothing, honest untrained states, and real-time analytics.

---

## Objectives

1. Capture continuous live webcam video on a standard CPU-only laptop without requiring an external GPU.
2. Extract 33 body landmarks (`x, y, z, visibility`) per frame using MediaPipe Pose Landmarker (`pose_landmarker_lite.task`) and render a clean skeleton overlay.
3. Enforce body visibility checks and exponential landmark smoothing to avoid classifying partial or missing poses.
4. Compute body-relative coordinates, joint angles, velocities, and temporal statistics over 30-frame sliding windows (`30 × 33 × 4 = 3,960` raw values per sequence).
5. Train and evaluate a Random Forest classifier with subject-independent/stratified validation and temporal prediction smoothing.
6. Provide an interactive Streamlit dashboard with live inference, session analytics, CSV export, in-app dataset collection, and model retraining.

---

## System Architecture

```text
ActSense project/
├── app.py                              # Streamlit entry point
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore
│
├── models/
│   └── pose_landmarker_lite.task       # MediaPipe Pose Landmarker Lite model
│
├── computer_vision/
│   ├── webcam.py                       # Thread-safe OpenCV webcam wrapper
│   ├── pose_detection.py               # MediaPipe PoseLandmarker, visibility checks, EMA smoothing & skeleton drawing
│   └── tracking.py                     # Multi-person centroid tracker with per-person smoothers
│
├── machine_learning/
│   ├── feature_extraction.py           # Missing-landmark interpolation, body normalization & kinematic features
│   ├── collect_data.py                 # Versioned .npz sequence dataset manager + CLI webcam recorder
│   ├── train_model.py                  # Leak-free train/test split, CV baseline comparison & RF training
│   ├── evaluate_model.py               # Accuracy, precision, recall, F1, per-class metrics & confusion matrix
│   ├── predict.py                      # Sliding-window SequenceBuffer, PredictionSmoother & ActivityPredictor
│   ├── data/                           # Labeled 30-frame sequences stored by activity class
│   └── models/                         # Saved classifier (.joblib), model_metadata.json, evaluation_report.json
│
├── services/
│   ├── camera_service.py               # End-to-end frame pipeline + real FPS telemetry
│   ├── activity_service.py             # Per-person sequence buffering, inference & live dataset recording
│   └── analytics_service.py            # Session history, activity episode merging, transitions & CSV export
│
├── frontend/
│   ├── styles.py                       # Dark charcoal UI theme & card styling
│   ├── components.py                   # KPI cards, live prediction card & Plotly analytics charts
│   └── dashboard.py                    # 7-page Streamlit dashboard + WebRTC / OpenCV live video
│
├── utils/
│   ├── config.py                       # Paths, supported activities, landmark indices & AppConfig
│   └── helpers.py                      # Timestamp, formatting & JSON helpers
│
└── tests/
    ├── test_feature_extraction.py
    ├── test_sequence_buffer.py
    ├── test_model_and_prediction.py
    └── test_analytics_and_history.py
```

---

## Technologies Used

- **Computer Vision**: `opencv-python`, `mediapipe` (Tasks Vision `PoseLandmarker`)
- **Machine Learning**: `scikit-learn` (`RandomForestClassifier`, `ExtraTreesClassifier`, `MLPClassifier` baseline comparison), `numpy`, `joblib`
- **Web Dashboard & Streaming**: `streamlit`, `streamlit-webrtc`, `av`, `plotly`, `pandas`
- **Testing**: `pytest`

---

## How the System Works

```text
Webcam / Browser Video
  → OpenCV / PyAV BGR Frame
  → MediaPipe PoseLandmarker (33 landmarks: x, y, z, visibility)
  → PersonTracker & LandmarkSmoother (EMA filtering)
  → Body Visibility Validation (shoulders, hips, knees, ankles)
  → Sliding-Window SequenceBuffer (30 consecutive frames)
  → Feature Extraction (joint angles, postural ratios, velocities, bounce dynamics)
  → Trained RandomForestClassifier (StandardScaler + RandomForest Pipeline)
  → PredictionSmoother (probability averaging + temporal consensus voting + confidence threshold)
  → SessionAnalytics (episode segmentation, transitions, CSV export)
  → Streamlit Dashboard
```

### Prediction States
- `NO_PERSON`: No human pose detected in frame.
- `LOW_VISIBILITY`: Person detected, but core landmarks (e.g., hips/legs) are out of frame or occluded. Never misclassified as `Standing`.
- `BUFFERING`: Valid pose visible; collecting initial 30 consecutive frames.
- `MODEL_NOT_TRAINED`: No trained model file exists yet on disk; random predictions are never generated.
- `UNCERTAIN`: Model confidence is below the configured threshold (default `55%`).
- `PREDICTED`: Confirmed activity label with smoothed confidence and class probability distribution.

---

## Machine Learning Workflow

1. **Sequence Representation**: Each training sample is a `(30, 33, 4)` float32 tensor (`30` frames, `33` landmarks, `x/y/z/visibility`).
2. **Missing-Landmark Handling**: Short occlusions are linearly interpolated across time; sequences with excessive missing/NaN frames are rejected.
3. **Body-Relative Normalization**: Coordinates are centered on the mid-hip and scaled by median torso length so predictions are invariant to camera distance and position in frame.
4. **Temporal & Kinematic Features (`machine_learning/feature_extraction.py`)**:
   - Knee, hip, elbow, and torso-tilt angles (`mean, std, min, max, range`).
   - Postural ratios (hip-to-ankle drop, hip-to-knee drop, stance width, wrist spread).
   - Joint speed statistics (`mean, std, max, RMS`) for wrists, knees, ankles, and hips.
   - Global vertical hip oscillation count, bounce acceleration, and body motion energy.
   - Normalized spatial summary statistics for key joints.
5. **Leak-Free Training & Validation (`machine_learning/train_model.py`)**:
   - Uses `GroupShuffleSplit` / `StratifiedGroupKFold` by `subject_id` when `>= 3` subjects exist to prevent subject data leakage, falling back to `StratifiedKFold` / stratified split when fewer subjects are present.
   - Evaluates **Random Forest** alongside cross-validated **ExtraTrees** and **MLP** baselines on the training split.
   - Persists `machine_learning/models/activity_classifier.joblib`, `model_metadata.json`, and `evaluation_report.json`.

---

## Dataset Information

- **Supported Classes**: `Standing`, `Sitting`, `Walking`, `Running`, `Jumping`.
- **Storage Format**: Compressed `.npz` files under `machine_learning/data/<Activity>/` containing `sequence (30,33,4)`, `label`, `subject_id`, `timestamp`, `visibility_score`, and `schema_version ("1.0")`.
- **Note**: This workspace starts with an empty dataset (`0` sequences) and no pre-trained model so no synthetic or fabricated benchmarks are presented. Collect real webcam sequences before training.

---

## Installation Instructions (Windows PowerShell)

1. **Create and activate a Python 3.10 virtual environment**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies**:
```powershell
python -m pip install -r requirements.txt
```

3. **Verify the MediaPipe Pose Landmarker model file**:
Ensure `models\pose_landmarker_lite.task` exists. If missing, download it with:
```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -OutFile "models\pose_landmarker_lite.task"
```

---

## Running Instructions (Windows PowerShell)

Start the Streamlit dashboard:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the local URL shown in the terminal (typically `http://localhost:8501`), choose **WebRTC (Browser Stream)** or **Local OpenCV Webcam**, and click **Start Camera**.

---

## Collecting Data & Training the Model

### Option A: Directly inside the Streamlit UI
1. Navigate to **Dataset Information** in the sidebar.
2. Open the WebRTC stream (or start the camera on **Dashboard**), stand so your full body is visible, select an activity label and `subject_id`, and click **Start Recording**.
3. Repeat for all 5 activities (`Standing`, `Sitting`, `Walking`, `Running`, `Jumping`)—recommended at least **15–30 sequences per class** across **multiple subjects** for subject-independent evaluation.
4. Navigate to **Model Information** and click **Train / Retrain Model**.

### Option B: Using the CLI
Collect 15 sequences per activity:
```powershell
.\.venv\Scripts\python.exe -m machine_learning.collect_data --label Standing --samples 15 --subject user_01
.\.venv\Scripts\python.exe -m machine_learning.collect_data --label Sitting --samples 15 --subject user_01
.\.venv\Scripts\python.exe -m machine_learning.collect_data --label Walking --samples 15 --subject user_01
.\.venv\Scripts\python.exe -m machine_learning.collect_data --label Running --samples 15 --subject user_01
.\.venv\Scripts\python.exe -m machine_learning.collect_data --label Jumping --samples 15 --subject user_01
```

Train and evaluate the classifier:
```powershell
.\.venv\Scripts\python.exe -m machine_learning.train_model
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Webcam Requirements

- Standard integrated or USB webcam (`640×480` or higher, `>= 15–30 FPS`).
- Adequate lighting and enough distance from the camera (typically 2–3 meters) so shoulders, hips, knees, and ankles remain in frame.
- Browser camera permission enabled when using **WebRTC (Browser Stream)** mode.

---

## Project Limitations

- Requires full-body (or upper + lower body) visibility; close-up head-and-shoulders framing triggers `LOW_VISIBILITY` instead of guessing an activity.
- Performance depends on lighting, camera angle, and collecting diverse multi-subject training sequences.
- Single-view 2D/pseudo-3D MediaPipe depth (`z`) can be noisy when moving directly toward or away from the camera.
- Physical webcam streaming was not tested in the headless verification environment; hardware camera behavior depends on local drivers and browser permissions.

---

## Future Improvements

- Add 1D CNN / Temporal Convolutional Network (TCN) training option once larger multi-subject datasets are collected.
- Support custom user-defined activity classes beyond the initial 5 activities.
- Add persistent SQLite/Parquet session history storage across restarts.
- Add optional multi-person analytics breakdown per tracked `person_id`.
