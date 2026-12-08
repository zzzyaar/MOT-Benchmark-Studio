"""OC-SORT runner skeleton.

Suggested backend:
    - boxmot.OcSort (pure motion, Observation-Centric SORT)
"""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class OCSORTTracker(BaseTracker):
    name = "ocsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker = None

    def reset(self) -> None:
        # TODO(组员-OC-SORT): 初始化 boxmot.OcSort 实例
        raise NotImplementedError("OCSORTTracker.reset() 尚未实现")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        # TODO(组员-OC-SORT): 更新并返回 List[TrackBox]
        raise NotImplementedError("OCSORTTracker.update() 尚未实现")
