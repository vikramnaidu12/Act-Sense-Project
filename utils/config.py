"""Central configuration and constants for ActSense AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
ML_DIR: Path = BASE_DIR / "machine_learning"
ML_DATA_DIR: Path = ML_DIR / "data"
ML_MODELS_DIR: Path = ML_DIR / "models"

# Model file paths
POSE_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "pose_landmarker_lite.task"
POSE_LANDMARKER_DOWNLOAD_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
ACTIVITY_MODEL_PATH: Path = ML_MODELS_DIR / "activity_classifier.joblib"
MODEL_METADATA_PATH: Path = ML_MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH: Path = ML_MODELS_DIR / "evaluation_report.json"

# Dataset & sequence configuration
DATASET_SCHEMA_VERSION: str = "1.0"
ACTIVITIES: Tuple[str, ...] = (
    "Standing",
    "Sitting",
    "Walking",
    "Running",
    "Jumping",
)

NUM_LANDMARKS: int = 33
VALUES_PER_LANDMARK: int = 4  # x, y, z, visibility
FRAME_FEATURE_COUNT: int = NUM_LANDMARKS * VALUES_PER_LANDMARK  # 132
SEQUENCE_LENGTH: int = 30
RAW_SEQUENCE_VALUES: int = SEQUENCE_LENGTH * FRAME_FEATURE_COUNT  # 3960

# Key MediaPipe Pose landmark indices
LANDMARK_INDICES: Dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Core landmarks required to consider a person reliably visible for HAR
REQUIRED_BODY_LANDMARKS: Tuple[int, ...] = (
    11,  # left_shoulder
    12,  # right_shoulder
    23,  # left_hip
    24,  # right_hip
    25,  # left_knee
    26,  # right_knee
    27,  # left_ankle
    28,  # right_ankle
)

# Consistent dark-UI color palette per activity (hex and BGR for OpenCV)
ACTIVITY_COLORS: Dict[str, str] = {
    "Standing": "#3B82F6",   # Blue
    "Sitting": "#8B5CF6",    # Violet
    "Walking": "#10B981",    # Emerald
    "Running": "#F59E0B",    # Amber
    "Jumping": "#EC4899",    # Pink
    "Uncertain": "#64748B",  # Slate
    "No Detection": "#475569",
}

# Prediction status constants
STATUS_PREDICTED = "PREDICTED"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_BUFFERING = "BUFFERING"
STATUS_LOW_VISIBILITY = "LOW_VISIBILITY"
STATUS_NO_PERSON = "NO_PERSON"
STATUS_MODEL_NOT_TRAINED = "MODEL_NOT_TRAINED"


@dataclass
class AppConfig:
    """Runtime configuration for camera, CV, ML, and smoothing."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    frame_skip: int = 1
    max_num_poses: int = 1

    # MediaPipe Pose Landmarker thresholds
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Body visibility checks
    min_landmark_visibility: float = 0.45
    min_required_visible_ratio: float = 0.75
    min_overall_visible_ratio: float = 0.50

    # Temporal landmark smoothing (EMA alpha in (0, 1]; higher = less lag, less smoothing)
    landmark_smoothing_alpha: float = 0.55

    # Prediction & temporal smoothing
    confidence_threshold: float = 0.55
    prediction_smoothing_window: int = 7
    prediction_min_consensus: int = 4
    prediction_stride: int = 2

    def to_dict(self) -> Dict[str, object]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def ensure_directories() -> None:
    """Create required data and model directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ML_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
