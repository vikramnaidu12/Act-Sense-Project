"""OpenCV webcam capture wrapper with Windows-friendly initialization and cleanup."""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class WebcamError(RuntimeError):
    """Raised when the webcam cannot be opened or loses connection."""


class WebcamCapture:
    """Thread-safe OpenCV webcam reader with graceful error handling and cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        max_consecutive_failures: int = 15,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.max_consecutive_failures = max_consecutive_failures

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._is_running = False
        self._consecutive_failures = 0
        self._last_error: Optional[str] = None

    @property
    def is_open(self) -> bool:
        """Return True if the capture device is initialized and opened."""
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent camera error message, if any."""
        return self._last_error

    def start(self) -> bool:
        """Open the webcam device and apply resolution/FPS settings."""
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                self._is_running = True
                return True

            cap: Optional[cv2.VideoCapture] = None
            # Prefer DirectShow on Windows for faster integrated webcam startup
            if platform.system().lower() == "windows":
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self.camera_index)
            else:
                cap = cv2.VideoCapture(self.camera_index)

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._cap = None
                self._is_running = False
                self._last_error = (
                    f"Unable to open webcam at index {self.camera_index}. "
                    "Verify the camera is connected and not in use by another app."
                )
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self._cap = cap
            self._is_running = True
            self._consecutive_failures = 0
            self._last_error = None
            return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame from the webcam."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                self._last_error = "Webcam is not open."
                return False, None

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    self._last_error = (
                        f"Webcam frame read failed {self._consecutive_failures} consecutive times."
                    )
                return False, None

            self._consecutive_failures = 0
            self._last_error = None
            return True, frame

    def get_actual_resolution(self) -> Tuple[int, int]:
        """Return the negotiated capture width and height."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return (0, 0)
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (w, h)

    def release(self) -> None:
        """Release the webcam device safely."""
        with self._lock:
            self._is_running = False
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None

    def stop(self) -> None:
        """Alias for release()."""
        self.release()

    def __enter__(self) -> "WebcamCapture":
        if not self.start():
            raise WebcamError(self._last_error or "Failed to start webcam.")
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release()

    @staticmethod
    def probe_available_cameras(max_index: int = 3) -> list[int]:
        """Probe camera indices 0..max_index and return available indices."""
        available: list[int] = []
        for idx in range(max_index + 1):
            cap = WebcamCapture(camera_index=idx)
            if cap.start():
                ok, _ = cap.read()
                if ok:
                    available.append(idx)
                cap.release()
            time.sleep(0.05)
        return available
