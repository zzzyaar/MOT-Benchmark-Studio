"""ByteTrack runner skeleton.

Suggested backend:
    - boxmot.ByteTrack (recommended for unified cached-detection evaluation)
    - or ultralytics YOLO.track(..., tracker="bytetrack.yaml")
"""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class ByteTrackTracker(BaseTracker):
    name = "bytetrack"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker = None

    def reset(self) -> None:
        # TODO(组员-ByteTrack): 在每个测试视频开始前重新初始化 ByteTrack 实例
        # 示例 (boxmot):
        #   from boxmot import ByteTrack
        #   self._tracker = ByteTrack(...)
        raise NotImplementedError("ByteTrackTracker.reset() 尚未实现")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        # TODO(组员-ByteTrack): 将 detections 转为 Nx6 numpy 数组 [x1,y1,x2,y2,conf,cls]
        # 调用 self._tracker.update(dets, frame_bgr) 并返回 List[TrackBox]
        raise NotImplementedError("ByteTrackTracker.update() 尚未实现")
