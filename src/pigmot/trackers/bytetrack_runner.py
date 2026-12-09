"""ByteTrack runner backed by boxmot.ByteTrack."""

from typing import Any, Dict, Optional

from ._boxmot_adapter import BoxMOTAdapter


def _build_bytetrack(params: Dict[str, Any]) -> Any:
    from boxmot import ByteTrack, ByteTrackConfig

    cfg = ByteTrackConfig(
        min_conf=float(params.get("min_conf", 0.1)),
        track_thresh=float(params.get("track_thresh", 0.45)),
        match_thresh=float(params.get("match_thresh", 0.8)),
        max_age=int(params.get("max_age", 30)),
        min_hits=int(params.get("min_hits", 3)),
        iou_threshold=float(params.get("iou_threshold", 0.3)),
    )
    return ByteTrack(cfg)


class ByteTrackTracker(BoxMOTAdapter):
    name = "bytetrack"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(_build_bytetrack, params=params)
