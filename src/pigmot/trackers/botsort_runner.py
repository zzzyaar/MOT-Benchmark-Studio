"""BoT-SORT runner backed by boxmot.BotSort."""

from typing import Any, Dict, Optional

from ._boxmot_adapter import BoxMOTAdapter


def _build_botsort(params: Dict[str, Any]) -> Any:
    from boxmot import BotSort, BotSortConfig, ReIDConfig

    use_reid = bool(params.get("use_embeddings", False))
    cfg = BotSortConfig(
        det_thresh=float(params.get("det_thresh", 0.25)),
        track_high_thresh=float(params.get("track_high_thresh", 0.5)),
        track_low_thresh=float(params.get("track_low_thresh", 0.1)),
        new_track_thresh=float(params.get("new_track_thresh", 0.6)),
        max_age=int(params.get("max_age", 30)),
        min_hits=int(params.get("min_hits", 3)),
        iou_threshold=float(params.get("iou_threshold", 0.3)),
        use_cmc=bool(params.get("use_cmc", True)),
        use_embeddings=use_reid,
    )
    if use_reid:
        reid_cfg = ReIDConfig(
            model=str(params.get("reid_model", "osnet-x0-25-msmt17")),
            device=str(params.get("device", "0")),
        )
        return BotSort(cfg, reid=reid_cfg)
    return BotSort(cfg)


class BoTSORTTracker(BoxMOTAdapter):
    name = "botsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(_build_botsort, params=params)
