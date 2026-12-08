"""Tracker registry mapping CLI names to teammate runner classes."""

from typing import Any, Dict, List, Optional, Type

from .base import BaseTracker, Detection, TrackBox
from .botsort_runner import BoTSORTTracker
from .bytetrack_runner import ByteTrackTracker
from .deepsort_runner import DeepSORTTracker
from .ocsort_runner import OCSORTTracker
from .tracktrack_runner import TrackTrackTracker

TRACKER_REGISTRY: Dict[str, Type[BaseTracker]] = {
    "bytetrack": ByteTrackTracker,
    "botsort": BoTSORTTracker,
    "ocsort": OCSORTTracker,
    "deepsort": DeepSORTTracker,
    "tracktrack": TrackTrackTracker,
}


def list_trackers() -> List[str]:
    return sorted(TRACKER_REGISTRY.keys())


def get_tracker(name: str, params: Optional[Dict[str, Any]] = None) -> BaseTracker:
    key = name.strip().lower().replace("-", "")
    if key not in TRACKER_REGISTRY:
        raise ValueError(
            f"Unknown tracker '{name}'. Available: {', '.join(list_trackers())}"
        )
    return TRACKER_REGISTRY[key](params=params)


__all__ = [
    "BaseTracker",
    "Detection",
    "TrackBox",
    "TRACKER_REGISTRY",
    "get_tracker",
    "list_trackers",
]
