"""Core inference, batch multi-tracker comparison, and telemetry engine."""

from __future__ import annotations

import csv
import json
import shutil
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from pigmot.data.darklabel import CLASSES
from pigmot.trackers import Detection, TrackBox, get_tracker, list_trackers

REPO_ROOT = Path(__file__).resolve().parents[3]
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
DEMO_RUNS_DIR = REPO_ROOT / "outputs" / "demo_runs"
DEMO_UPLOADS_DIR = REPO_ROOT / "outputs" / "demo_uploads"
TEST_VIDEOS_DIR = REPO_ROOT / "data" / "PIG22_subset" / "videos" / "test"
VAL_RESULTS_CSV = REPO_ROOT / "runs" / "detect" / "pig22_yolo" / "results.csv"

TRACKER_DISPLAY: Dict[str, str] = {
    "ocsort": "OC-SORT",
    "tracktrack": "TrackTrack (CVPR 2025)",
    "botsort": "BoT-SORT",
    "bytetrack": "ByteTrack",
    "deepsort": "DeepSORT",
}

TRACKER_SHORT: Dict[str, str] = {
    "ocsort": "OC-SORT",
    "tracktrack": "TrackTrack",
    "botsort": "BoT-SORT",
    "bytetrack": "ByteTrack",
    "deepsort": "DeepSORT",
}

PRESET_DESCRIPTIONS: Dict[str, str] = {
    "15": "测试视频 15 · 清晰标准场景 (约7头猪 · 含进食/躺卧/站立)",
    "16": "测试视频 16 · 进食行为高频场景 (约15头猪 · 交错活跃)",
    "17": "测试视频 17 · 中等遮挡密集场景 (约16头猪 · 频繁换位)",
    "18": "测试视频 18 · 躺卧集群场景 (约13头猪 · 贴靠紧密)",
    "19": "测试视频 19 · 高拥挤低光照挑战 (约14头猪 · 复杂遮挡)",
}

CLS_BGR: Dict[str, Tuple[int, int, int]] = {
    "eat": (46, 204, 113),    # emerald
    "lie": (246, 130, 59),    # blue
    "other": (168, 85, 247),  # purple
    "stand": (38, 178, 245),  # amber
}


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Deterministic vivid BGR color per track ID."""
    r = (53 * track_id + 90) % 215 + 40
    g = (113 * track_id + 130) % 215 + 40
    b = (197 * track_id + 70) % 215 + 40
    return int(b), int(g), int(r)


def draw_annotations(
    frame_bgr: np.ndarray,
    tracks: List[TrackBox],
    history: Dict[int, Deque[Tuple[int, int]]],
    tracker_label: str,
    frame_idx: int,
    total_frames: int,
    fps_value: float,
    show_trails: bool = True,
    show_conf: bool = True,
    max_width: int = 1280,
) -> Tuple[np.ndarray, Counter, List[Dict[str, Any]]]:
    """Draw readable tracking boxes, filled tag pills, trails, and return stats."""
    vis = frame_bgr.copy()
    cls_counts: Counter = Counter()
    frame_tracks: List[Dict[str, Any]] = []

    for trk in tracks:
        color = color_for_id(trk.track_id)
        x1, y1, x2, y2 = int(round(trk.x1)), int(round(trk.y1)), int(round(trk.x2)), int(round(trk.y2))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        history[trk.track_id].append((cx, cy))

        if show_trails:
            pts = list(history[trk.track_id])
            for i in range(1, len(pts)):
                cv2.line(vis, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        cls_name = CLASSES[trk.class_id] if 0 <= trk.class_id < len(CLASSES) else "other"
        cls_counts[cls_name] += 1
        frame_tracks.append(
            {"id": int(trk.track_id), "cls": cls_name, "conf": round(float(trk.conf), 2)}
        )

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
        label = f"ID:{trk.track_id} {cls_name}"
        if show_conf and trk.conf > 0:
            label += f" {trk.conf:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tag_y1 = max(0, y1 - th - 10)
        tag_y2 = tag_y1 + th + 10
        cv2.rectangle(vis, (x1, tag_y1), (x1 + tw + 12, tag_y2), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 6, tag_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    # Compact HUD banner in top-left
    hud = f"{tracker_label} | Frame {frame_idx}/{total_frames if total_frames > 0 else '-'} | {fps_value:.1f} FPS | Targets {len(tracks)}"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.80, 2)
    cv2.rectangle(vis, (14, 14), (14 + hw + 24, 14 + hh + 20), (15, 23, 42), -1)
    cv2.rectangle(vis, (14, 14), (14 + hw + 24, 14 + hh + 20), (56, 189, 248), 2)
    cv2.putText(vis, hud, (26, 14 + hh + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (241, 245, 249), 2, cv2.LINE_AA)

    h, w = vis.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        vis = cv2.resize(vis, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return vis, cls_counts, frame_tracks


@dataclass
class BatchJobState:
    run_id: str
    status: str = "queued"  # queued | running | done | error | canceled
    stage: str = "准备任务..."
    progress: float = 0.0
    error: str = ""
    video_name: str = ""
    source_path: str = ""
    total_frames: int = 0
    native_fps: float = 5.0
    conf_thres: float = 0.25
    agnostic_nms: bool = True
    detect_time_s: float = 0.0
    detect_fps: float = 0.0
    trackers: List[str] = field(default_factory=list)
    completed_trackers: List[str] = field(default_factory=list)
    metrics_by_tracker: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    frames_by_tracker: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    frame_jpegs: Dict[str, List[bytes]] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class PigDemoEngine:
    """Thread-safe model manager, batch multi-tracker runner, and optional live streamer."""

    def __init__(self, weights_path: Path) -> None:
        self.weights_path = weights_path
        self.model = None
        self.model_error = ""
        self.device_label = "检测中..."
        self.model_lock = threading.Lock()
        self.model_ready = False

        # Batch jobs cache (keep up to 4 most recent runs in memory)
        self.jobs: Dict[str, BatchJobState] = {}
        self.jobs_lock = threading.Lock()
        self.active_job_cancel = threading.Event()

        # Optional live stream state (never autostarted)
        self.live_lock = threading.Lock()
        self.live_stop = threading.Event()
        self.live_pause = threading.Event()
        self.live_thread: Optional[threading.Thread] = None
        self.live_latest_jpeg: Optional[bytes] = None
        self.live_latest_bgr: Optional[np.ndarray] = None
        self.live_stats: Dict[str, Any] = {
            "running": False,
            "paused": False,
            "status": "待机（未开启实时推理）",
            "tracker": "tracktrack",
            "source_label": "",
            "frame_idx": 0,
            "total_frames": 0,
            "fps": 0.0,
            "total_pigs": 0,
            "cls_counts": {c: 0 for c in CLASSES},
            "id_rows": [],
        }

        DEMO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        DEMO_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _load_model_worker(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            if not self.weights_path.exists():
                self.model_error = f"未找到权重文件: {self.weights_path}"
                return
            self.device_label = "CUDA GPU (RTX 3060)" if torch.cuda.is_available() else "CPU"
            m = YOLO(str(self.weights_path))
            with self.model_lock:
                self.model = m
                self.model_ready = True
        except Exception as exc:
            self.model_error = str(exc)

    def get_system_info(self) -> Dict[str, Any]:
        presets = self.list_presets()
        return {
            "model_ready": self.model_ready,
            "model_error": self.model_error,
            "weights": self.weights_path.name,
            "device": self.device_label,
            "trackers": [
                {"id": k, "name": TRACKER_DISPLAY.get(k, k), "short": TRACKER_SHORT.get(k, k)}
                for k in ["ocsort", "tracktrack", "botsort", "bytetrack", "deepsort"]
                if k in list_trackers()
            ],
            "presets": presets,
            "classes": list(CLASSES),
        }

    def list_presets(self) -> List[Dict[str, Any]]:
        presets: List[Dict[str, Any]] = []
        if TEST_VIDEOS_DIR.exists():
            for mp4 in sorted(TEST_VIDEOS_DIR.glob("*/*.mp4")):
                seq = mp4.parent.name
                cap = cv2.VideoCapture(str(mp4))
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 300
                fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 5.0
                cap.release()
                presets.append(
                    {
                        "id": f"test_{seq}",
                        "seq": seq,
                        "kind": "video",
                        "label": PRESET_DESCRIPTIONS.get(seq, f"测试视频 {seq}"),
                        "path": str(mp4),
                        "frames": n_frames,
                        "fps": round(fps, 1),
                        "size_mb": round(mp4.stat().st_size / (1024 * 1024), 1),
                    }
                )
        return presets

    def get_benchmark_data(self) -> Dict[str, Any]:
        """Load formal evaluation results from outputs/metrics/*.csv & YOLO val results."""
        sum_csv = METRICS_DIR / "summary.csv"
        seq_csv = METRICS_DIR / "per_sequence.csv"
        summary_rows: List[Dict[str, Any]] = []
        per_seq_rows: List[Dict[str, Any]] = []

        if sum_csv.exists():
            df = pd.read_csv(sum_csv).sort_values(by="HOTA(%)", ascending=False)
            for _, r in df.iterrows():
                key = str(r["Tracker"])
                summary_rows.append(
                    {
                        "tracker": key,
                        "name": TRACKER_DISPLAY.get(key, key),
                        "short": TRACKER_SHORT.get(key, key),
                        "hota": round(float(r["HOTA(%)"]), 2),
                        "deta": round(float(r["DetA(%)"]), 2),
                        "assa": round(float(r["AssA(%)"]), 2),
                        "idf1": round(float(r["IDF1(%)"]), 2),
                        "mota": round(float(r["MOTA(%)"]), 2),
                        "idsw": int(r["IDSW"]),
                        "fp": int(r["FP"]),
                        "fn": int(r["FN"]),
                    }
                )

        if seq_csv.exists():
            dfs = pd.read_csv(seq_csv)
            for _, r in dfs.iterrows():
                key = str(r["Tracker"])
                per_seq_rows.append(
                    {
                        "seq": str(r["Seq"]),
                        "tracker": key,
                        "name": TRACKER_SHORT.get(key, key),
                        "hota": round(float(r["HOTA(%)"]), 2),
                        "idf1": round(float(r["IDF1(%)"]), 2),
                        "mota": round(float(r["MOTA(%)"]), 2),
                        "idsw": int(r["IDSW"]),
                        "fp": int(r["FP"]),
                        "fn": int(r["FN"]),
                    }
                )

        detector_info = {
            "model": "YOLO11s",
            "best_epoch": 23,
            "early_stop_epoch": 48,
            "precision": 64.0,
            "recall": 79.6,
            "map50": 74.4,
            "map50_95": 57.2,
            "per_class": [
                {"name": "eat (进食)", "p": 67.6, "r": 99.7, "map50": 88.2},
                {"name": "lie (躺卧)", "p": 71.9, "r": 98.3, "map50": 96.9},
                {"name": "stand (站立)", "p": 93.6, "r": 70.5, "map50": 91.7},
                {"name": "other (其他)", "p": 23.1, "r": 50.0, "map50": 20.8},
            ],
        }
        return {
            "summary": summary_rows,
            "per_sequence": per_seq_rows,
            "detector": detector_info,
            "dataset_note": "PIG22_subset 测试集 15~19（共 1,500 帧、19,500 个 GT 目标框，共享 YOLO11s agnostic_nms=True 检测输入 17,452 框）",
        }

    def resolve_source(self, source_id: str) -> Tuple[Path, str, str]:
        """Resolve preset ID or uploaded file ID to (path, kind, display_name)."""
        for p in self.list_presets():
            if p["id"] == source_id:
                return Path(p["path"]), p["kind"], p["label"]

        upload_meta = DEMO_UPLOADS_DIR / f"{source_id}.json"
        if upload_meta.exists():
            info = json.loads(upload_meta.read_text(encoding="utf-8"))
            return Path(info["path"]), info["kind"], info["name"]
        raise FileNotFoundError(f"未找到视频/图像源: {source_id}")

    def save_uploaded_file(self, filename: str, data: bytes) -> Dict[str, Any]:
        ext = Path(filename).suffix.lower() or ".mp4"
        kind = "image" if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} else "video"
        file_id = f"up_{uuid.uuid4().hex[:10]}"
        saved_path = DEMO_UPLOADS_DIR / f"{file_id}{ext}"
        saved_path.write_bytes(data)
        meta = {"id": file_id, "name": filename, "kind": kind, "path": str(saved_path)}
        (DEMO_UPLOADS_DIR / f"{file_id}.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        return meta

    def _detect_frame(self, frame_bgr: np.ndarray, conf: float, agnostic_nms: bool = True) -> List[Detection]:
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
        with self.model_lock:
            if self.model is None:
                raise RuntimeError("YOLO11s 模型尚未加载完成")
            res = self.model.predict(
                frame_bgr,
                conf=conf,
                iou=0.50,
                agnostic_nms=agnostic_nms,
                imgsz=640,
                device=device,
                verbose=False,
            )[0]
        dets: List[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for box, c, cls_id in zip(xyxy, confs, clss):
                dets.append(
                    Detection(float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(c), int(cls_id))
                )
        return dets

    # ------------------------------------------------------------------
    # Batch multi-tracker offline inference + cached smooth playback
    # ------------------------------------------------------------------
    def start_batch_job(
        self,
        source_id: str,
        trackers: List[str],
        conf_thres: float = 0.25,
        agnostic_nms: bool = True,
        max_frames: int = 0,
        show_trails: bool = True,
        show_conf: bool = True,
    ) -> BatchJobState:
        if not self.model_ready:
            raise RuntimeError(self.model_error or "模型正在加载中，请稍候 1~2 秒。")
        valid_trackers = [t for t in trackers if t in list_trackers()]
        if not valid_trackers:
            raise ValueError("请至少选择一种跟踪算法。")

        src_path, kind, display_name = self.resolve_source(source_id)
        if kind != "video":
            raise ValueError("批量对比推理仅支持视频文件；图片请使用单图推理或实时模式。")

        self.stop_live()
        self.active_job_cancel.clear()

        run_id = uuid.uuid4().hex[:10]
        job = BatchJobState(
            run_id=run_id,
            status="queued",
            stage="正在读取视频并初始化检测器...",
            video_name=display_name,
            source_path=str(src_path),
            conf_thres=conf_thres,
            agnostic_nms=agnostic_nms,
            trackers=valid_trackers,
        )
        with self.jobs_lock:
            # Trim older runs to keep memory bounded
            if len(self.jobs) >= 4:
                oldest = sorted(self.jobs.values(), key=lambda j: j.created_at)[0].run_id
                self.jobs.pop(oldest, None)
            self.jobs[run_id] = job

        threading.Thread(
            target=self._run_batch_worker,
            args=(job, max_frames, show_trails, show_conf),
            daemon=True,
        ).start()
        return job

    def _run_batch_worker(
        self,
        job: BatchJobState,
        max_frames: int,
        show_trails: bool,
        show_conf: bool,
    ) -> None:
        import torch

        try:
            job.status = "running"
            cap = cv2.VideoCapture(job.source_path)
            if not cap.isOpened():
                raise RuntimeError(f"无法打开视频: {job.source_path}")

            raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            native_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 5.0
            job.native_fps = native_fps
            target_total = min(raw_total, max_frames) if (max_frames > 0 and raw_total > 0) else (max_frames or raw_total)

            # Pass 1: Read frames + run shared YOLO11s detection ONCE
            raw_frames: List[np.ndarray] = []
            cached_dets: List[List[Detection]] = []
            t_det_start = time.perf_counter()
            idx = 0
            while not self.active_job_cancel.is_set():
                if max_frames > 0 and idx >= max_frames:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                idx += 1
                dets = self._detect_frame(frame_bgr, job.conf_thres, job.agnostic_nms)
                raw_frames.append(frame_bgr)
                cached_dets.append(dets)
                denom = max(target_total, idx, 1)
                # Detection pass accounts for first 35% of overall progress
                job.stage = f"阶段 1/2 · 共享 YOLO11s 检测 ({idx}/{target_total or '?'})"
                job.progress = round(min(35.0, (idx / denom) * 35.0), 1)
            cap.release()

            if self.active_job_cancel.is_set():
                job.status = "canceled"
                job.stage = "任务已取消"
                return
            if not raw_frames:
                raise RuntimeError("视频未读取到有效帧。")

            n_frames = len(raw_frames)
            job.total_frames = n_frames
            job.detect_time_s = round(time.perf_counter() - t_det_start, 3)
            job.detect_fps = round(n_frames / max(job.detect_time_s, 1e-4), 2)

            device = "0" if torch.cuda.is_available() else "cpu"
            n_trks = len(job.trackers)

            # Pass 2: Run each selected tracker cleanly over the shared detections
            for t_i, trk_name in enumerate(job.trackers):
                if self.active_job_cancel.is_set():
                    job.status = "canceled"
                    job.stage = "任务已取消"
                    return

                tracker = get_tracker(trk_name, params={"device": device})
                tracker.reset()
                history: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))

                track_time_s = 0.0
                render_time_s = 0.0
                track_frame_counts: Counter = Counter()
                id_cls_hist: Dict[int, Counter] = defaultdict(Counter)
                cls_total: Counter = Counter()
                frame_meta_list: List[Dict[str, Any]] = []
                jpeg_list: List[bytes] = []

                base_pct = 35.0 + (t_i / n_trks) * 65.0
                span_pct = 65.0 / n_trks

                for f_idx, (frame_bgr, dets) in enumerate(zip(raw_frames, cached_dets), start=1):
                    if self.active_job_cancel.is_set():
                        job.status = "canceled"
                        job.stage = "任务已取消"
                        return

                    t0 = time.perf_counter()
                    tracks = tracker.update(dets, frame_bgr)
                    dt_trk = time.perf_counter() - t0
                    track_time_s += dt_trk

                    t1 = time.perf_counter()
                    inst_fps = 1.0 / max(dt_trk + (job.detect_time_s / n_frames), 1e-4)
                    vis, cls_counts, f_tracks = draw_annotations(
                        frame_bgr,
                        tracks,
                        history,
                        TRACKER_SHORT.get(trk_name, trk_name),
                        f_idx,
                        n_frames,
                        inst_fps,
                        show_trails=show_trails,
                        show_conf=show_conf,
                        max_width=1280,
                    )
                    ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                    render_time_s += time.perf_counter() - t1
                    if ok_enc:
                        jpeg_list.append(buf.tobytes())

                    cls_total.update(cls_counts)
                    for ft in f_tracks:
                        tid = ft["id"]
                        track_frame_counts[tid] += 1
                        id_cls_hist[tid][ft["cls"]] += 1

                    # Snapshot cumulative top IDs so UI scrubber updates instantaneously
                    cum_rows = []
                    for tid_k, cnt_map in sorted(id_cls_hist.items()):
                        tot_f = sum(cnt_map.values())
                        dom_c = cnt_map.most_common(1)[0][0]
                        cur_c = next((ft["cls"] for ft in f_tracks if ft["id"] == tid_k), "-")
                        cum_rows.append({"id": tid_k, "cur": cur_c, "frames": tot_f, "main": dom_c})

                    frame_meta_list.append(
                        {
                            "frame_idx": f_idx,
                            "total_pigs": len(tracks),
                            "cls_counts": {c: int(cls_counts.get(c, 0)) for c in CLASSES},
                            "id_rows": cum_rows,
                        }
                    )

                    if f_idx % 5 == 0 or f_idx == n_frames:
                        job.stage = f"阶段 2/2 · 运行 {TRACKER_SHORT.get(trk_name, trk_name)} ({t_i + 1}/{n_trks}) · 第 {f_idx}/{n_frames} 帧"
                        job.progress = round(base_pct + (f_idx / n_frames) * span_pct, 1)

                lengths = list(track_frame_counts.values())
                total_boxes = sum(lengths)
                unique_ids = len(lengths)
                avg_len = (total_boxes / unique_ids) if unique_ids > 0 else 0.0
                max_len = max(lengths) if lengths else 0
                algo_time_s = job.detect_time_s + track_time_s
                total_with_render_s = algo_time_s + render_time_s
                cls_sum = max(1, sum(cls_total.values()))

                job.frame_jpegs[trk_name] = jpeg_list
                job.frames_by_tracker[trk_name] = frame_meta_list
                job.metrics_by_tracker[trk_name] = {
                    "tracker": trk_name,
                    "name": TRACKER_DISPLAY.get(trk_name, trk_name),
                    "short": TRACKER_SHORT.get(trk_name, trk_name),
                    "frames": n_frames,
                    "detect_time_s": round(job.detect_time_s, 2),
                    "track_time_s": round(track_time_s, 3),
                    "render_time_s": round(render_time_s, 2),
                    "algo_total_s": round(algo_time_s, 2),
                    "wall_total_s": round(total_with_render_s, 2),
                    "track_ms_per_frame": round((track_time_s * 1000.0) / n_frames, 2),
                    "track_only_fps": round(n_frames / max(track_time_s, 1e-4), 1),
                    "e2e_fps": round(n_frames / max(algo_time_s, 1e-4), 1),
                    "unique_ids": unique_ids,
                    "avg_track_frames": round(avg_len, 1),
                    "continuity_pct": round((avg_len / n_frames) * 100.0, 1),
                    "max_track_frames": max_len,
                    "avg_targets_per_frame": round(total_boxes / n_frames, 2),
                    "total_boxes": total_boxes,
                    "behavior_counts": {c: int(cls_total.get(c, 0)) for c in CLASSES},
                    "behavior_pcts": {c: round((cls_total.get(c, 0) / cls_sum) * 100.0, 1) for c in CLASSES},
                }
                job.completed_trackers.append(trk_name)

            # Release raw uncompressed video frames from memory once rendered JPEGs exist
            raw_frames.clear()
            job.progress = 100.0
            job.stage = f"全部完成：已生成 {len(job.completed_trackers)} 组可切换结果视频与实测统计"
            job.status = "done"
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.stage = f"推理出错: {exc}"

    def cancel_batch_job(self) -> None:
        self.active_job_cancel.set()

    def get_job_status(self, run_id: str) -> Dict[str, Any]:
        with self.jobs_lock:
            job = self.jobs.get(run_id)
        if job is None:
            raise KeyError(f"未找到任务: {run_id}")
        return {
            "run_id": job.run_id,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
            "error": job.error,
            "video_name": job.video_name,
            "total_frames": job.total_frames,
            "native_fps": job.native_fps,
            "conf_thres": job.conf_thres,
            "agnostic_nms": job.agnostic_nms,
            "detect_time_s": job.detect_time_s,
            "detect_fps": job.detect_fps,
            "trackers": job.trackers,
            "completed_trackers": job.completed_trackers,
            "metrics": [job.metrics_by_tracker[t] for t in job.completed_trackers if t in job.metrics_by_tracker],
        }

    def get_batch_frame_jpeg(self, run_id: str, tracker: str, frame_1based: int) -> bytes:
        with self.jobs_lock:
            job = self.jobs.get(run_id)
        if job is None or tracker not in job.frame_jpegs:
            raise KeyError("Frame not ready")
        jpegs = job.frame_jpegs[tracker]
        idx = max(0, min(len(jpegs) - 1, frame_1based - 1))
        return jpegs[idx]

    def get_batch_frame_meta(self, run_id: str, tracker: str, frame_1based: int) -> Dict[str, Any]:
        with self.jobs_lock:
            job = self.jobs.get(run_id)
        if job is None or tracker not in job.frames_by_tracker:
            raise KeyError("Frame metadata not ready")
        metas = job.frames_by_tracker[tracker]
        idx = max(0, min(len(metas) - 1, frame_1based - 1))
        return metas[idx]

    def export_batch_csv(self, run_id: str, tracker: str) -> str:
        with self.jobs_lock:
            job = self.jobs.get(run_id)
        if job is None or tracker not in job.frames_by_tracker:
            raise KeyError("No tracker data to export")
        # Build per-ID cumulative counts from the final frame snapshot
        last_meta = job.frames_by_tracker[tracker][-1]
        lines = ["track_id,total_frames,dominant_behavior"]
        for row in last_meta["id_rows"]:
            lines.append(f"{row['id']},{row['frames']},{row['main']}")
        return "\n".join(lines) + "\n"

    def save_batch_screenshot(self, run_id: str, tracker: str, frame_1based: int) -> Path:
        jpeg = self.get_batch_frame_jpeg(run_id, tracker, frame_1based)
        out_dir = REPO_ROOT / "outputs" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{tracker}_f{frame_1based}_{ts}.jpg"
        out_path.write_bytes(jpeg)
        return out_path

    # ------------------------------------------------------------------
    # Optional Single-Tracker Live Mode (never autostarted)
    # ------------------------------------------------------------------
    def start_live(
        self,
        source_mode: str,
        source_id: Optional[str],
        tracker_name: str,
        conf_thres: float = 0.25,
        agnostic_nms: bool = True,
        show_trails: bool = True,
        show_conf: bool = True,
        loop_video: bool = True,
        camera_index: int = 0,
    ) -> None:
        if not self.model_ready:
            raise RuntimeError(self.model_error or "模型正在加载中，请稍候 1~2 秒。")
        self.stop_live()
        self.live_stop.clear()
        self.live_pause.clear()

        self.live_thread = threading.Thread(
            target=self._live_worker,
            args=(source_mode, source_id, tracker_name, conf_thres, agnostic_nms, show_trails, show_conf, loop_video, camera_index),
            daemon=True,
        )
        self.live_thread.start()

    def stop_live(self) -> None:
        self.live_stop.set()
        self.live_pause.clear()
        if self.live_thread is not None and self.live_thread.is_alive():
            self.live_thread.join(timeout=1.5)
        self.live_thread = None
        with self.live_lock:
            self.live_stats["running"] = False
            self.live_stats["paused"] = False
            self.live_stats["status"] = "已停止实时推理"

    def toggle_live_pause(self) -> bool:
        if self.live_pause.is_set():
            self.live_pause.clear()
            paused = False
        else:
            self.live_pause.set()
            paused = True
        with self.live_lock:
            self.live_stats["paused"] = paused
            self.live_stats["status"] = "实时推理已暂停" if paused else "实时推理运行中"
        return paused

    def get_source_preview_jpeg(self, source_id: str) -> bytes:
        src_path, kind, _ = self.resolve_source(source_id)
        if kind == "image":
            img = cv2.imread(str(src_path))
        else:
            cap = cv2.VideoCapture(str(src_path))
            ok, img = cap.read() if cap.isOpened() else (False, None)
            cap.release()
            if not ok:
                img = None
        if img is None:
            raise RuntimeError(f"无法读取预览帧: {src_path}")
        h, w = img.shape[:2]
        if w > 1280:
            img = cv2.resize(img, (1280, max(1, int(round(h * 1280.0 / w)))), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if not ok_enc:
            raise RuntimeError("预览图编码失败")
        return buf.tobytes()

    def save_live_screenshot(self) -> Path:
        with self.live_lock:
            jpeg = self.live_latest_jpeg
            tracker = str(self.live_stats.get("tracker", "live"))
            frame_idx = int(self.live_stats.get("frame_idx", 0))
        if not jpeg:
            raise RuntimeError("当前没有可保存的实时画面")
        out_dir = REPO_ROOT / "outputs" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"live_{tracker}_f{frame_idx}_{ts}.jpg"
        out_path.write_bytes(jpeg)
        return out_path

    def export_live_csv(self) -> Tuple[str, str]:
        with self.live_lock:
            rows = list(self.live_stats.get("id_rows", []))
            tracker = str(self.live_stats.get("tracker", "live"))
        lines = ["track_id,total_frames,current_behavior,dominant_behavior"]
        for r in rows:
            lines.append(f"{r['id']},{r['frames']},{r['cur']},{r['main']}")
        return tracker, "\n".join(lines) + "\n"

    def _live_worker(
        self,
        source_mode: str,
        source_id: Optional[str],
        tracker_name: str,
        conf_thres: float,
        agnostic_nms: bool,
        show_trails: bool,
        show_conf: bool,
        loop_video: bool,
        camera_index: int,
    ) -> None:
        import torch

        try:
            device = "0" if torch.cuda.is_available() else "cpu"
            if source_mode == "image":
                src_path, _, label = self.resolve_source(source_id or "")
                img = cv2.imread(str(src_path))
                if img is None:
                    raise RuntimeError(f"无法读取图像: {src_path}")
                t0 = time.perf_counter()
                dets = self._detect_frame(img, conf_thres, agnostic_nms)
                tracks = [TrackBox(d.x1, d.y1, d.x2, d.y2, idx + 1, d.conf, d.class_id) for idx, d in enumerate(dets)]
                dt = max(time.perf_counter() - t0, 1e-4)
                hist: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=1))
                vis, cls_counts, f_tracks = draw_annotations(
                    img, tracks, hist, "YOLO11s", 1, 1, 1.0 / dt, show_trails=False, show_conf=show_conf
                )
                ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                with self.live_lock:
                    if ok_enc:
                        self.live_latest_jpeg = buf.tobytes()
                    self.live_latest_bgr = vis
                    self.live_stats = {
                        "running": False,
                        "paused": False,
                        "status": f"单图检测完成 ({label})",
                        "tracker": tracker_name,
                        "source_label": label,
                        "frame_idx": 1,
                        "total_frames": 1,
                        "fps": round(1.0 / dt, 1),
                        "total_pigs": len(tracks),
                        "cls_counts": {c: int(cls_counts.get(c, 0)) for c in CLASSES},
                        "id_rows": [{"id": ft["id"], "cur": ft["cls"], "frames": 1, "main": ft["cls"]} for ft in f_tracks],
                    }
                return

            if source_mode == "camera":
                src: Any = camera_index
                label = f"摄像头 {camera_index}"
            else:
                src_path, _, label = self.resolve_source(source_id or "")
                src = str(src_path)

            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise RuntimeError(f"无法打开实时视频源: {src}")

            tracker = get_tracker(tracker_name, params={"device": device})
            tracker.reset()
            history: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))
            id_counts: Dict[int, Counter] = defaultdict(Counter)
            id_last: Dict[int, str] = {}
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if source_mode == "video" else 0
            frame_idx = 0

            with self.live_lock:
                self.live_stats["running"] = True
                self.live_stats["status"] = f"实时推理中: {label} [{TRACKER_SHORT.get(tracker_name, tracker_name)}]"

            try:
                while not self.live_stop.is_set():
                    if self.live_pause.is_set():
                        time.sleep(0.05)
                        continue
                    ok, frame_bgr = cap.read()
                    if not ok:
                        if source_mode == "video" and loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            frame_idx = 0
                            tracker.reset()
                            history.clear()
                            id_counts.clear()
                            id_last.clear()
                            continue
                        break

                    frame_idx += 1
                    t0 = time.perf_counter()
                    dets = self._detect_frame(frame_bgr, conf_thres, agnostic_nms)
                    tracks = tracker.update(dets, frame_bgr)
                    dt = max(time.perf_counter() - t0, 1e-4)
                    fps_val = 1.0 / dt

                    vis, cls_counts, f_tracks = draw_annotations(
                        frame_bgr,
                        tracks,
                        history,
                        TRACKER_SHORT.get(tracker_name, tracker_name),
                        frame_idx,
                        total_frames,
                        fps_val,
                        show_trails=show_trails,
                        show_conf=show_conf,
                    )
                    for ft in f_tracks:
                        id_counts[ft["id"]][ft["cls"]] += 1
                        id_last[ft["id"]] = ft["cls"]

                    id_rows = []
                    for tid_k in sorted(id_counts.keys()):
                        cnt = id_counts[tid_k]
                        id_rows.append(
                            {
                                "id": tid_k,
                                "cur": id_last.get(tid_k, "-"),
                                "frames": int(sum(cnt.values())),
                                "main": cnt.most_common(1)[0][0],
                            }
                        )

                    ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    with self.live_lock:
                        if ok_enc:
                            self.live_latest_jpeg = buf.tobytes()
                        self.live_latest_bgr = vis
                        self.live_stats = {
                            "running": True,
                            "paused": False,
                            "status": f"实时推理中 · {TRACKER_SHORT.get(tracker_name, tracker_name)}",
                            "tracker": tracker_name,
                            "source_label": label,
                            "frame_idx": frame_idx,
                            "total_frames": total_frames,
                            "fps": round(fps_val, 1),
                            "total_pigs": len(tracks),
                            "cls_counts": {c: int(cls_counts.get(c, 0)) for c in CLASSES},
                            "id_rows": id_rows,
                        }
            finally:
                cap.release()
                with self.live_lock:
                    self.live_stats["running"] = False
                    if not self.live_stop.is_set():
                        self.live_stats["status"] = "实时推理播放结束"
        except Exception as exc:
            with self.live_lock:
                self.live_stats["running"] = False
                self.live_stats["status"] = f"实时推理出错: {exc}"
