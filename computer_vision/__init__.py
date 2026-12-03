"""Computer vision modules for webcam capture, pose detection, and tracking."""

from computer_vision.pose_detection import POSE_CONNECTIONS, LandmarkSmoother, PoseDetectionResult, PoseDetector
from computer_vision.tracking import PersonTracker, TrackedPerson
from computer_vision.webcam import WebcamCapture, WebcamError

__all__ = [
    "POSE_CONNECTIONS",
    "LandmarkSmoother",
    "PoseDetectionResult",
    "PoseDetector",
    "PersonTracker",
    "TrackedPerson",
    "WebcamCapture",
    "WebcamError",
]
