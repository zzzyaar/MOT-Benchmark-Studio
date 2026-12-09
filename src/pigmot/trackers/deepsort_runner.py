"""DeepSORT runner backed by deep-sort-realtime."""

from typing import Any, Dict, List, Optional

from .base import BaseTracker, Detection, TrackBox


class DeepSORTTracker(BaseTracker):
    name = "deepsort"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._tracker: Optional[Any] = None

    def reset(self) -> None:
        from deep_sort_realtime.deepsort_tracker import DeepSort

        device = str(self.params.get("device", "0"))
        use_gpu = device.lower() != "cpu"
        self._tracker = DeepSort(
            max_age=int(self.params.get("max_age", 30)),
            n_init=int(self.params.get("n_init", 3)),
            max_iou_distance=float(self.params.get("max_iou_distance", 0.7)),
            max_cosine_distance=float(self.params.get("max_cosine_distance", 0.2)),
            embedder=str(self.params.get("embedder", "mobilenet")),
            embedder_gpu=use_gpu,
            bgr=True,
        )

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[Any] = None,
    ) -> List[TrackBox]:
        if self._tracker is None:
            self.reset()
        if frame_bgr is None:
            raise ValueError("DeepSORTTracker.update() requires frame_bgr for appearance embeddings.")

        raw_dets = [
            (
                [d.x1, d.y1, max(0.0, d.x2 - d.x1), max(0.0, d.y2 - d.y1)],
                float(d.conf),
                int(d.class_id),
            )
            for d in detections
        ]
        tracks = self._tracker.update_tracks(raw_dets, frame=frame_bgr)
        results: List[TrackBox] = []
        for trk in tracks:
            if not trk.is_confirmed() or getattr(trk, "time_since_update", 0) > 0:
                continue
            ltrb = trk.to_ltrb()
            det_cls = trk.get_det_class()
            det_conf = trk.get_det_conf()
            results.append(
                TrackBox(
                    x1=float(ltrb[0]),
                    y1=float(ltrb[1]),
                    x2=float(ltrb[2]),
                    y2=float(ltrb[3]),
                    track_id=int(trk.track_id),
                    conf=float(det_conf) if det_conf is not None else 1.0,
                    class_id=int(det_cls) if det_cls is not None else 0,
                )
            )
        return results
