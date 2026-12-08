"""TrackTrack (CVPR 2025) runner skeleton.

Official repo reference:
    https://github.com/kamkyu94/TrackTrack (Focusing on Tracks for Online MOT)
"""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class TrackTrackTracker(BaseTracker):
    name = "tracktrack"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker = None

    def reset(self) -> None:
        # TODO(组员-TrackTrack): 初始化 TrackTrack 跟踪器（注意 TPA 与 TAI 参数）
        raise NotImplementedError("TrackTrackTracker.reset() 尚未实现")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        # TODO(组员-TrackTrack): 接入 TrackTrack 推理接口并返回 List[TrackBox]
        raise NotImplementedError("TrackTrackTracker.update() 尚未实现")
