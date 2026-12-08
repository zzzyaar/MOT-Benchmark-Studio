"""Unified tracker interface for all 5 MOT algorithms.

Every teammate implements one subclass of ``BaseTracker`` in their own module:
- bytetrack_runner.py
- botsort_runner.py
- ocsort_runner.py
- deepsort_runner.py
- tracktrack_runner.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Detection:
    """Single detector output bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    class_id: int


@dataclass
class TrackBox:
    """Single tracked object output in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int
    conf: float
    class_id: int

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def to_mot_line(self, frame_id_1based: int) -> str:
        """Format as standard MOTChallenge prediction row."""
        return (
            f"{frame_id_1based},{self.track_id},"
            f"{self.x1:.2f},{self.y1:.2f},{self.width:.2f},{self.height:.2f},"
            f"{self.conf:.4f},{self.class_id + 1},-1,-1"
        )


class BaseTracker(ABC):
    """Abstract base class all tracker runners must implement."""

    name: str = "base"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self.params: Dict[str, Any] = params or {}

    @abstractmethod
    def reset(self) -> None:
        """Reset internal tracker state before processing a new video."""

    @abstractmethod
    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        """Update tracker with one frame of detections and return active tracks."""
