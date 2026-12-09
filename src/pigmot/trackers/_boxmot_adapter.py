"""Shared adapter utilities for boxmot 26.x trackers."""

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .base import BaseTracker, Detection, TrackBox


def detections_to_numpy(detections: List[Detection]) -> np.ndarray:
    """Convert Detection objects into Nx6 float32 array [x1, y1, x2, y2, conf, cls]."""
    if not detections:
        return np.empty((0, 6), dtype=np.float32)
    rows = [
        [d.x1, d.y1, d.x2, d.y2, d.conf, float(d.class_id)]
        for d in detections
    ]
    return np.asarray(rows, dtype=np.float32)


def boxmot_output_to_tracks(raw_tracks: Any) -> List[TrackBox]:
    """Convert boxmot Nx8 ndarray [x1, y1, x2, y2, id, conf, cls, ind] to TrackBox list."""
    if raw_tracks is None:
        return []
    arr = np.asarray(raw_tracks)
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    results: List[TrackBox] = []
    for row in arr:
        # boxmot assigns 0-based track IDs; shift to 1-based positive IDs for MOTChallenge.
        tid = int(row[4]) + 1
        results.append(
            TrackBox(
                x1=float(row[0]),
                y1=float(row[1]),
                x2=float(row[2]),
                y2=float(row[3]),
                track_id=tid,
                conf=float(row[5]),
                class_id=int(row[6]),
            )
        )
    return results


class BoxMOTAdapter(BaseTracker):
    """Base adapter wrapping a boxmot tracker factory."""

    def __init__(
        self,
        factory: Callable[[Dict[str, Any]], Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(params)
        self._factory = factory
        self._tracker: Optional[Any] = None

    def reset(self) -> None:
        self._tracker = self._factory(self.params)

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        if self._tracker is None:
            self.reset()
        dets_np = detections_to_numpy(detections)
        raw = self._tracker.update(dets_np, frame_bgr)
        return boxmot_output_to_tracks(raw)
