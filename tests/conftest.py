"""Shared pytest fixtures for ActSense AI tests."""

from __future__ import annotations

from typing import Iterator

import pytest

from services.camera_service import CameraPipelineService
from utils.config import AppConfig, POSE_LANDMARKER_MODEL_PATH


@pytest.fixture(scope="session")
def shared_pipeline() -> Iterator[CameraPipelineService]:
    """Reuse one CameraPipelineService across the test session (mirrors @st.cache_resource)."""
    if not POSE_LANDMARKER_MODEL_PATH.exists():
        pytest.skip("pose_landmarker_lite.task not present")
    service = CameraPipelineService(config=AppConfig(frame_width=640, frame_skip=2))
    try:
        yield service
    finally:
        service.close()
