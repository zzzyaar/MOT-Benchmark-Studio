"""OC-SORT runner backed by boxmot.OcSort."""

from typing import Any, Dict, Optional

from ._boxmot_adapter import BoxMOTAdapter


def _build_ocsort(params: Dict[str, Any]) -> Any:
    from boxmot import OcSort, OcSortConfig

    cfg = OcSortConfig(
        det_thresh=float(params.get("det_thresh", 0.25)),
        max_age=int(params.get("max_age", 30)),
        min_hits=int(params.get("min_hits", 3)),
        iou_threshold=float(params.get("iou_threshold", 0.3)),
    )
    return OcSort(cfg)


class OCSORTTracker(BoxMOTAdapter):
    name = "ocsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(_build_ocsort, params=params)
