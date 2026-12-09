"""Interactive desktop showcase app for live pig behavior detection & MOT tracking.

Supports:
- Single image inference, local video playback (loops by default for demo), and webcam stream
- Live switching across all 5 MOT algorithms (TrackTrack, BoT-SORT, ByteTrack, OC-SORT, DeepSORT)
- Real-time behavior counts (eat / lie / stand / other), per-ID duration table, screenshot & CSV export

Usage:
    python scripts/demo_app.py
    python scripts/demo_app.py --autostart --video data/PIG22_subset/videos/test/15/15.mp4 --tracker tracktrack
"""

import argparse
import csv
import queue
import sys
import threading
import time
import tkinter as tk
from collections import Counter, defaultdict, deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Deque, Dict, List, Optional, Tuple

import cv2
from PIL import Image, ImageTk

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.data.darklabel import CLASSES  # noqa: E402
from pigmot.trackers import Detection, TrackBox, get_tracker, list_trackers  # noqa: E402

CLASS_CN = {
    "eat": "进食 (eat)",
    "lie": "躺卧 (lie)",
    "other": "其他 (other)",
    "stand": "站立 (stand)",
}


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    r = (37 * track_id + 80) % 255
    g = (97 * track_id + 120) % 255
    b = (173 * track_id + 60) % 255
    return int(b), int(g), int(r)


class PigDemoApp:
    def __init__(
        self,
        root: tk.Tk,
        weights_path: Path,
        default_video: Path,
        default_tracker: str,
        autostart: bool = False,
    ) -> None:
        self.root = root
        self.root.title("群养生猪行为识别与多目标跟踪实时推理系统 (YOLO11s + 5 MOT)")
        self.root.geometry("1360x780")
        self.root.minsize(1100, 680)
        self.root.configure(bg="#0F172A")

        self.weights_path = weights_path
        self.source_mode = "video"  # "image" | "video" | "camera"
        self.source_path: Optional[Path] = default_video if default_video.exists() else None
        self.camera_index = 0

        self.model = None
        self.model_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None
        self.frame_queue: "queue.Queue[dict]" = queue.Queue(maxsize=2)

        # Latest rendered frame & stats for screenshot/export
        self.latest_bgr = None
        self.id_history_counts: Dict[int, Counter] = defaultdict(Counter)
        self.id_last_cls: Dict[int, str] = {}
        self.current_photo = None
        self.canvas_img_id = None
        self.canvas_placeholder_id = None

        # Tk variables
        self.var_tracker = tk.StringVar(value=default_tracker)
        self.var_conf = tk.DoubleVar(value=0.25)
        self.var_show_trails = tk.BooleanVar(value=True)
        self.var_show_conf = tk.BooleanVar(value=True)
        self.var_loop = tk.BooleanVar(value=True)
        self.var_status = tk.StringVar(value="正在准备模型...")
        self.var_fps = tk.StringVar(value="FPS: --")
        self.var_frame_info = tk.StringVar(value="帧进度: --")
        self.var_total_pigs = tk.StringVar(value="当前目标数: 0")
        self.var_cls_counts = {
            c: tk.StringVar(value="0") for c in CLASSES
        }

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(50, self._poll_queue)
        self.root.after(100, lambda: self._load_model_async(autostart=autostart))

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Treeview", background="#1E293B", foreground="#E2E8F0", fieldbackground="#1E293B", rowheight=24)
        style.configure("Treeview.Heading", background="#334155", foreground="#F8FAFC", font=("Microsoft YaHei", 9, "bold"))

        # Top control bar
        top_bar = tk.Frame(self.root, bg="#1E293B", height=52, padx=12, pady=8)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        btn_cfg = dict(font=("Microsoft YaHei", 9, "bold"), relief=tk.FLAT, padx=10, pady=5, cursor="hand2")
        tk.Button(top_bar, text="打开图片", bg="#334155", fg="white", command=self._choose_image, **btn_cfg).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="打开视频", bg="#334155", fg="white", command=self._choose_video, **btn_cfg).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="摄像头流", bg="#334155", fg="white", command=self._choose_camera, **btn_cfg).pack(side=tk.LEFT, padx=4)

        tk.Frame(top_bar, bg="#475569", width=2).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        tk.Button(top_bar, text="▶ 开始推理", bg="#2563EB", fg="white", command=self.start_inference, **btn_cfg).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="⏸ 暂停/继续", bg="#D97706", fg="white", command=self.toggle_pause, **btn_cfg).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="⏹ 停止", bg="#DC2626", fg="white", command=self.stop_inference, **btn_cfg).pack(side=tk.LEFT, padx=4)

        tk.Label(top_bar, textvariable=self.var_status, bg="#1E293B", fg="#93C5FD", font=("Microsoft YaHei", 9)).pack(side=tk.RIGHT, padx=8)

        # Main split area
        main_area = tk.Frame(self.root, bg="#0F172A", padx=10, pady=10)
        main_area.pack(fill=tk.BOTH, expand=True)

        # Right dashboard panel MUST be packed before left expand=True area so it keeps fixed width
        right_panel = tk.Frame(main_area, bg="#1E293B", width=380, padx=12, pady=12)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        # Left video canvas (fixed propagation + tk.Canvas prevents image resize feedback loop)
        left_frame = tk.Frame(main_area, bg="#020617", bd=1, relief=tk.SOLID)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        left_frame.pack_propagate(False)
        self.video_canvas = tk.Canvas(left_frame, bg="#020617", highlightthickness=0, bd=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas_placeholder_id = self.video_canvas.create_text(
            460,
            320,
            text="等待加载视频或图像...",
            fill="#64748B",
            font=("Microsoft YaHei", 12),
        )
        self.video_canvas.bind("<Configure>", self._on_canvas_configure)

        def section_title(txt: str) -> None:
            tk.Label(right_panel, text=txt, bg="#1E293B", fg="#60A5FA", font=("Microsoft YaHei", 10, "bold"), anchor="w").pack(fill=tk.X, pady=(8, 4))

        section_title("1. 模型与跟踪算法设置")
        w_row = tk.Frame(right_panel, bg="#1E293B")
        w_row.pack(fill=tk.X, pady=2)
        self.lbl_weights = tk.Label(w_row, text=f"权重: {self.weights_path.name}", bg="#1E293B", fg="#E2E8F0", font=("Microsoft YaHei", 9), anchor="w")
        self.lbl_weights.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(w_row, text="切换", bg="#334155", fg="white", font=("Microsoft YaHei", 8), relief=tk.FLAT, command=self._choose_weights).pack(side=tk.RIGHT)

        t_row = tk.Frame(right_panel, bg="#1E293B")
        t_row.pack(fill=tk.X, pady=4)
        tk.Label(t_row, text="跟踪器:", bg="#1E293B", fg="#E2E8F0", font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        combo = ttk.Combobox(t_row, textvariable=self.var_tracker, values=list_trackers(), state="readonly", width=18)
        combo.pack(side=tk.RIGHT)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._on_tracker_changed())

        c_row = tk.Frame(right_panel, bg="#1E293B")
        c_row.pack(fill=tk.X, pady=2)
        tk.Label(c_row, text="置信度:", bg="#1E293B", fg="#E2E8F0", font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        tk.Scale(c_row, variable=self.var_conf, from_=0.10, to=0.80, resolution=0.05, orient=tk.HORIZONTAL, bg="#1E293B", fg="#E2E8F0", highlightthickness=0, length=180).pack(side=tk.RIGHT)

        chk_row = tk.Frame(right_panel, bg="#1E293B")
        chk_row.pack(fill=tk.X, pady=2)
        chk_cfg = dict(bg="#1E293B", fg="#CBD5E1", selectcolor="#0F172A", activebackground="#1E293B", font=("Microsoft YaHei", 9))
        tk.Checkbutton(chk_row, text="轨迹线", variable=self.var_show_trails, **chk_cfg).pack(side=tk.LEFT)
        tk.Checkbutton(chk_row, text="置信度", variable=self.var_show_conf, **chk_cfg).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(chk_row, text="循环播放", variable=self.var_loop, **chk_cfg).pack(side=tk.LEFT)

        section_title("2. 实时运行状态与行为统计")
        info_card = tk.Frame(right_panel, bg="#0F172A", padx=10, pady=8)
        info_card.pack(fill=tk.X, pady=2)
        for v in (self.var_fps, self.var_frame_info, self.var_total_pigs):
            tk.Label(info_card, textvariable=v, bg="#0F172A", fg="#F8FAFC", font=("Microsoft YaHei", 9), anchor="w").pack(fill=tk.X)

        cls_grid = tk.Frame(right_panel, bg="#0F172A", padx=10, pady=6)
        cls_grid.pack(fill=tk.X, pady=4)
        for idx, cls_name in enumerate(CLASSES):
            row = idx // 2
            col = idx % 2
            cell = tk.Frame(cls_grid, bg="#0F172A", pady=2)
            cell.grid(row=row, column=col, sticky="ew", padx=6)
            tk.Label(cell, text=f"{CLASS_CN[cls_name]}:", bg="#0F172A", fg="#94A3B8", font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
            tk.Label(cell, textvariable=self.var_cls_counts[cls_name], bg="#0F172A", fg="#34D399", font=("Microsoft YaHei", 9, "bold")).pack(side=tk.LEFT, padx=4)
        cls_grid.columnconfigure(0, weight=1)
        cls_grid.columnconfigure(1, weight=1)

        section_title("3. 个体 ID 行为累计统计")
        tree_frame = tk.Frame(right_panel, bg="#1E293B")
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=4)
        self.tree = ttk.Treeview(tree_frame, columns=("id", "cur", "frames", "main"), show="headings", height=10)
        for col_id, col_txt, col_w in [("id", "ID", 45), ("cur", "当前行为", 80), ("frames", "帧数", 55), ("main", "主要行为", 85)]:
            self.tree.heading(col_id, text=col_txt)
            self.tree.column(col_id, width=col_w, anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=sb.set)

        # Bottom export buttons
        bot_row = tk.Frame(right_panel, bg="#1E293B", pady=6)
        bot_row.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Button(bot_row, text="📸 保存当前截图", bg="#0D9488", fg="white", command=self._save_screenshot, **btn_cfg).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(bot_row, text="📊 导出统计 CSV", bg="#7C3AED", fg="white", command=self._export_csv, **btn_cfg).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

    def _load_model_async(self, autostart: bool = False) -> None:
        def _worker() -> None:
            try:
                from ultralytics import YOLO
                import torch

                if not self.weights_path.exists():
                    self.root.after(0, lambda: self.var_status.set(f"未找到权重: {self.weights_path}"))
                    return
                device_msg = "CUDA GPU" if torch.cuda.is_available() else "CPU"
                self.root.after(0, lambda: self.var_status.set(f"正在加载 YOLO11s ({device_msg})..."))
                m = YOLO(str(self.weights_path))
                with self.model_lock:
                    self.model = m
                self.root.after(0, lambda: self.var_status.set(f"模型就绪 ({device_msg}) | {self.weights_path.name}"))
                if autostart and self.source_path is not None:
                    self.root.after(200, self.start_inference)
            except Exception as exc:
                self.root.after(0, lambda: self.var_status.set(f"模型加载失败: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _choose_weights(self) -> None:
        p = filedialog.askopenfilename(title="选择 YOLO 权重文件", filetypes=[("PyTorch Weights", "*.pt")])
        if p:
            self.weights_path = Path(p)
            self.lbl_weights.config(text=f"权重: {self.weights_path.name}")
            self.stop_inference()
            self._load_model_async(autostart=False)

    def _choose_image(self) -> None:
        p = filedialog.askopenfilename(title="选择测试图片", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if p:
            self.source_mode = "image"
            self.source_path = Path(p)
            self.start_inference()

    def _choose_video(self) -> None:
        p = filedialog.askopenfilename(
            title="选择测试视频",
            initialdir=str(REPO_ROOT / "data" / "PIG22_subset" / "videos" / "test"),
            filetypes=[("Videos", "*.mp4 *.avi *.mkv *.mov")],
        )
        if p:
            self.source_mode = "video"
            self.source_path = Path(p)
            self.start_inference()

    def _choose_camera(self) -> None:
        self.source_mode = "camera"
        self.start_inference()

    def _on_tracker_changed(self) -> None:
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.start_inference()

    def toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.var_status.set("已恢复推理")
        else:
            self.pause_event.set()
            self.var_status.set("已暂停")

    def stop_inference(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.5)
        self.worker_thread = None
        self.var_status.set("已停止")

    def start_inference(self) -> None:
        with self.model_lock:
            if self.model is None:
                messagebox.showinfo("提示", "模型还在加载中，请稍候 1~2 秒。")
                return
        if self.source_mode in ("image", "video") and (self.source_path is None or not self.source_path.exists()):
            messagebox.showwarning("提示", "请先选择有效的图片或视频文件。")
            return

        self.stop_inference()
        self.stop_event.clear()
        self.pause_event.clear()
        self.id_history_counts.clear()
        self.id_last_cls.clear()

        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

        tracker_name = self.var_tracker.get()
        if self.source_mode == "image":
            self.worker_thread = threading.Thread(target=self._run_image, args=(tracker_name,), daemon=True)
        else:
            self.worker_thread = threading.Thread(target=self._run_stream, args=(tracker_name,), daemon=True)
        self.worker_thread.start()

    def _detect_frame(self, frame_bgr) -> List[Detection]:
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
        conf = float(self.var_conf.get())
        with self.model_lock:
            res = self.model.predict(frame_bgr, conf=conf, iou=0.50, imgsz=640, device=device, verbose=False)[0]
        dets: List[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for box, c, cls_id in zip(xyxy, confs, clss):
                dets.append(Detection(float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(c), int(cls_id)))
        return dets

    def _annotate(
        self,
        frame_bgr,
        tracks: List[TrackBox],
        history: Dict[int, Deque[Tuple[int, int]]],
        fps: float,
        frame_idx: int,
        total_frames: int,
        tracker_name: str,
    ):
        vis = frame_bgr.copy()
        show_trails = self.var_show_trails.get()
        show_conf = self.var_show_conf.get()
        cls_counts: Counter = Counter()

        for trk in tracks:
            color = _color_for_id(trk.track_id)
            x1, y1, x2, y2 = int(round(trk.x1)), int(round(trk.y1)), int(round(trk.x2)), int(round(trk.y2))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            history[trk.track_id].append((cx, cy))

            if show_trails:
                pts = list(history[trk.track_id])
                for i in range(1, len(pts)):
                    cv2.line(vis, pts[i - 1], pts[i], color, 2)

            cls_name = CLASSES[trk.class_id] if 0 <= trk.class_id < len(CLASSES) else "other"
            cls_counts[cls_name] += 1
            self.id_history_counts[trk.track_id][cls_name] += 1
            self.id_last_cls[trk.track_id] = cls_name

            label = f"ID:{trk.track_id} {cls_name}"
            if show_conf:
                label += f" {trk.conf:.2f}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

        banner = f"{tracker_name.upper()} | Frame {frame_idx}/{total_frames if total_frames > 0 else '-'} | FPS {fps:.1f} | Pigs {len(tracks)}"
        cv2.rectangle(vis, (12, 12), (780, 52), (15, 23, 42), -1)
        cv2.putText(vis, banner, (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (56, 189, 248), 2, cv2.LINE_AA)
        return vis, cls_counts

    def _run_image(self, tracker_name: str) -> None:
        img = cv2.imread(str(self.source_path))
        if img is None:
            self.root.after(0, lambda: self.var_status.set("读取图片失败"))
            return
        t0 = time.perf_counter()
        dets = self._detect_frame(img)
        tracks = [TrackBox(d.x1, d.y1, d.x2, d.y2, idx + 1, d.conf, d.class_id) for idx, d in enumerate(dets)]
        dt = max(time.perf_counter() - t0, 1e-4)
        hist: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=1))
        vis, cls_counts = self._annotate(img, tracks, hist, 1.0 / dt, 1, 1, "YOLO11s")
        self._push_frame(vis, cls_counts, 1.0 / dt, 1, 1, len(tracks), f"单图推理完成 ({self.source_path.name})")

    def _run_stream(self, tracker_name: str) -> None:
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
        tracker = get_tracker(tracker_name, params={"device": device})
        tracker.reset()
        history: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))

        src = self.camera_index if self.source_mode == "camera" else str(self.source_path)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.root.after(0, lambda: self.var_status.set(f"无法打开视频源: {src}"))
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.source_mode == "video" else 0
        frame_idx = 0
        try:
            while not self.stop_event.is_set():
                if self.pause_event.is_set():
                    time.sleep(0.05)
                    continue

                ok, frame_bgr = cap.read()
                if not ok:
                    if self.source_mode == "video" and self.var_loop.get():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_idx = 0
                        tracker.reset()
                        history.clear()
                        self.id_history_counts.clear()
                        self.id_last_cls.clear()
                        continue
                    break

                frame_idx += 1
                t0 = time.perf_counter()
                dets = self._detect_frame(frame_bgr)
                tracks = tracker.update(dets, frame_bgr)
                dt = max(time.perf_counter() - t0, 1e-4)
                fps = 1.0 / dt
                vis, cls_counts = self._annotate(frame_bgr, tracks, history, fps, frame_idx, total_frames, tracker_name)
                src_name = f"Camera {self.camera_index}" if self.source_mode == "camera" else self.source_path.name
                self._push_frame(vis, cls_counts, fps, frame_idx, total_frames, len(tracks), f"实时推理中: {src_name} [{tracker_name}]")
        finally:
            cap.release()
            if not self.stop_event.is_set():
                self.root.after(0, lambda: self.var_status.set("推理播放结束"))

    def _push_frame(self, vis_bgr, cls_counts: Counter, fps: float, frame_idx: int, total_frames: int, total_pigs: int, status: str) -> None:
        payload = {
            "bgr": vis_bgr,
            "cls_counts": cls_counts,
            "fps": fps,
            "frame_idx": frame_idx,
            "total_frames": total_frames,
            "total_pigs": total_pigs,
            "status": status,
        }
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        self.frame_queue.put(payload)

    def _on_canvas_configure(self, event) -> None:
        if self.canvas_placeholder_id is not None:
            self.video_canvas.coords(self.canvas_placeholder_id, event.width // 2, event.height // 2)
        if self.canvas_img_id is not None:
            self.video_canvas.coords(self.canvas_img_id, event.width // 2, event.height // 2)

    def _poll_queue(self) -> None:
        try:
            item = self.frame_queue.get_nowait()
            self.latest_bgr = item["bgr"]
            self.var_fps.set(f"推理速度: {item['fps']:.1f} FPS")
            tot = item["total_frames"]
            self.var_frame_info.set(f"帧进度: {item['frame_idx']} / {tot if tot > 0 else '实时'}")
            self.var_total_pigs.set(f"当前目标数: {item['total_pigs']} 头")
            self.var_status.set(item["status"])
            for c in CLASSES:
                self.var_cls_counts[c].set(str(item["cls_counts"].get(c, 0)))

            # Resize preserving aspect ratio inside the fixed canvas bounds
            cw = self.video_canvas.winfo_width()
            ch = self.video_canvas.winfo_height()
            if cw <= 1 or ch <= 1:
                cw, ch = 900, 620
            h, w = self.latest_bgr.shape[:2]
            scale = min(cw / w, ch / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            rgb = cv2.cvtColor(cv2.resize(self.latest_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            self.current_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            if self.canvas_placeholder_id is not None:
                self.video_canvas.delete(self.canvas_placeholder_id)
                self.canvas_placeholder_id = None
            if self.canvas_img_id is None:
                self.canvas_img_id = self.video_canvas.create_image(
                    cw // 2, ch // 2, image=self.current_photo, anchor=tk.CENTER
                )
            else:
                self.video_canvas.itemconfig(self.canvas_img_id, image=self.current_photo)
                self.video_canvas.coords(self.canvas_img_id, cw // 2, ch // 2)

            # Refresh ID table every 3 frames
            if item["frame_idx"] % 3 == 1:
                self._refresh_id_table()
        except queue.Empty:
            pass
        self.root.after(15, self._poll_queue)

    def _refresh_id_table(self) -> None:
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)
        for tid in sorted(self.id_history_counts.keys()):
            cnt = self.id_history_counts[tid]
            total_fr = sum(cnt.values())
            main_cls = cnt.most_common(1)[0][0] if cnt else "-"
            cur_cls = self.id_last_cls.get(tid, "-")
            self.tree.insert("", tk.END, values=(tid, cur_cls, total_fr, main_cls))

    def _save_screenshot(self) -> None:
        if self.latest_bgr is None:
            messagebox.showinfo("提示", "当前没有可保存的画面。")
            return
        out_dir = REPO_ROOT / "outputs" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{self.var_tracker.get()}_{ts}.jpg"
        cv2.imwrite(str(out_path), self.latest_bgr)
        self.var_status.set(f"截图已保存: {out_path.name}")
        messagebox.showinfo("保存成功", f"已保存截图到:\n{out_path}")

    def _export_csv(self) -> None:
        if not self.id_history_counts:
            messagebox.showinfo("提示", "暂无统计数据可导出，请先运行推理。")
            return
        out_dir = REPO_ROOT / "outputs" / "stats"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"behavior_stats_{self.var_tracker.get()}_{ts}.csv"
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", "total_frames", "eat_frames", "lie_frames", "stand_frames", "other_frames", "dominant_behavior"])
            for tid in sorted(self.id_history_counts.keys()):
                cnt = self.id_history_counts[tid]
                tot = sum(cnt.values())
                dom = cnt.most_common(1)[0][0] if cnt else ""
                writer.writerow([tid, tot, cnt.get("eat", 0), cnt.get("lie", 0), cnt.get("stand", 0), cnt.get("other", 0), dom])
        self.var_status.set(f"统计已导出: {out_path.name}")
        messagebox.showinfo("导出成功", f"已导出个体行为统计到:\n{out_path}")

    def _on_close(self) -> None:
        self.stop_inference()
        self.root.destroy()


def main() -> None:
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Interactive Pig Behavior Detection & MOT Showcase GUI")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "best.pt")
    parser.add_argument("--video", type=Path, default=REPO_ROOT / "data" / "PIG22_subset" / "videos" / "test" / "15" / "15.mp4")
    parser.add_argument("--tracker", type=str, default="tracktrack", choices=list_trackers())
    parser.add_argument("--autostart", action="store_true", help="Automatically start live inference on launch")
    args = parser.parse_args()

    root = tk.Tk()
    PigDemoApp(root, args.weights, args.video, args.tracker, autostart=args.autostart)
    root.mainloop()


if __name__ == "__main__":
    main()
