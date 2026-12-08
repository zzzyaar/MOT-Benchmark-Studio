"""BoT-SORT runner skeleton.

Suggested backend:
    - boxmot.BotSort (supports ReID weights + CMC)
    - or ultralytics YOLO.track(..., tracker="botsort.yaml")
"""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class BoTSORTTracker(BaseTracker):
    name = "botsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker = None

    def reset(self) -> None:
        # TODO(组员-BoT-SORT): 初始化 boxmot.BotSort 实例（可按需开启/关闭 ReID）
        raise NotImplementedError("BoTSORTTracker.reset() 尚未实现")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        # TODO(组员-BoT-SORT): 更新并返回 List[TrackBox]
        raise NotImplementedError("BoTSORTTracker.update() 尚未实现")
