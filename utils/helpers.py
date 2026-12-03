"""General helper utilities for ActSense AI."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert a #RRGGBB hex string into an OpenCV BGR tuple."""
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return (246, 130, 59)  # fallback blue
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a readable string (e.g. '1m 24s')."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide numerator by denominator, returning default if denominator is near zero."""
    if abs(denominator) < 1e-8 or math.isnan(denominator) or math.isinf(denominator):
        return default
    return float(numerator / denominator)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file if it exists, otherwise return an empty dict."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write a dictionary cleanly to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def sanitize_identifier(value: str, fallback: str = "subject_01") -> str:
    """Sanitize a label or subject identifier for filesystem-safe usage."""
    allowed: Iterable[str] = (ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value.strip())
    cleaned = "".join(allowed).strip("_")
    return cleaned or fallback
