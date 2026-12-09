"""TrackTrack (CVPR 2025) runner wrapping third_party/TrackTrack/3. Tracker."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseTracker, Detection, TrackBox

_TRACKTRACK_ROOT = (
    Path(__file__).resolve().parents[3] / "third_party" / "TrackTrack" / "3. Tracker"
)


class _IdentityCMC:
    """Stationary-camera CMC stub (pigpen overhead cameras have no GMC files)."""

    def __init__(self, vid_name: str = "") -> None:
        self.vid_name = vid_name

    def get_warp_matrix(self) -> np.ndarray:
        return np.eye(2, 3, dtype=np.float64)


def _ensure_tracktrack_modules() -> Any:
    if not _TRACKTRACK_ROOT.exists():
        raise FileNotFoundError(
            f"未找到 TrackTrack 源码目录: {_TRACKTRACK_ROOT}\n"
            "请先执行: git clone --depth 1 https://github.com/kamkyu94/TrackTrack.git third_party/TrackTrack"
        )
    root_str = str(_TRACKTRACK_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    # TrackTrack's utils.py imports `lap` at module level even though TPA uses associate().
    if "lap" not in sys.modules:
        sys.modules["lap"] = types.ModuleType("lap")

    import trackers.tracker as tt_tracker  # type: ignore

    tt_tracker.CMC = _IdentityCMC
    return tt_tracker.Tracker


def _match_class_id(box_xyxy: np.ndarray, detections: List[Detection]) -> int:
    if not detections:
        return 0
    best_iou = -1.0
    best_cls = detections[0].class_id
    ax1, ay1, ax2, ay2 = float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3])
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    for d in detections:
        ix1 = max(ax1, d.x1)
        iy1 = max(ay1, d.y1)
        ix2 = min(ax2, d.x2)
        iy2 = min(ay2, d.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_b = max(0.0, d.x2 - d.x1) * max(0.0, d.y2 - d.y1)
        union = area_a + area_b - inter
        iou = inter / union if union > 0.0 else 0.0
        if iou > best_iou:
            best_iou = iou
            best_cls = d.class_id
    return best_cls


class TrackTrackTracker(BaseTracker):
    name = "tracktrack"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker: Optional[Any] = None

    def reset(self) -> None:
        TrackerCls = _ensure_tracktrack_modules()
        args = SimpleNamespace(
            min_len=int(self.params.get("min_len", 3)),
            max_time_lost=int(self.params.get("max_time_lost", 30)),
            penalty_p=float(self.params.get("penalty_p", 0.20)),
            penalty_q=float(self.params.get("penalty_q", 0.40)),
            reduce_step=float(self.params.get("reduce_step", 0.05)),
            tai_thr=float(self.params.get("tai_thr", 0.55)),
            init_thr=float(self.params.get("init_thr", 0.50)),
            det_thr=float(self.params.get("det_thr", 0.45)),
            match_thr=float(self.params.get("match_thr", 0.70)),
            data_path="",
        )
        self._tracker = TrackerCls(args, vid_name="pig22")

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        if self._tracker is None:
            self.reset()

        if not detections:
            self._tracker.update_without_detections()
            return []

        # Columns: [x1, y1, x2, y2, score, class_id, unit_feature]
        dets_arr = np.asarray(
            [[d.x1, d.y1, d.x2, d.y2, d.conf, float(d.class_id), 1.0] for d in detections],
            dtype=np.float64,
        )
        active = self._tracker.update(dets_arr, dets_arr)
        results: List[TrackBox] = []
        for trk in active:
            if trk.end_frame_id != self._tracker.frame_id:
                continue
            box = trk.x1y1x2y2
            results.append(
                TrackBox(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    track_id=int(trk.track_id),
                    conf=float(trk.score),
                    class_id=_match_class_id(box, detections),
                )
            )
        return results
