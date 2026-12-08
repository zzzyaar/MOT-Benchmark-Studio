"""DeepSORT runner skeleton.

Suggested backend:
    - boxmot.DeepOcSort / deep-sort-realtime / official DeepSORT repo
"""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class DeepSORTTracker(BaseTracker):
    name = "deepsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker = None

    def reset(self) -> None:
        # TODO(组员-DeepSORT): 初始化 DeepSORT（需要加载 ReID 特征权重及 frame_bgr）
        raise NotImplementedError("DeepSORTTracker.reset() 尚未实现")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        # TODO(组员-DeepSORT): 更新并返回 List[TrackBox]
        raise NotImplementedError("DeepSORTTracker.update() 尚未实现")
