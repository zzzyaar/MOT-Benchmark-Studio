"""Unified visualization tool for Word report and PPT screenshots.

Draws bounding boxes, behavior labels (eat/lie/other/stand), tracking IDs,
and recent trajectory tails onto test videos and saves selected keyframes.

Usage:
    python scripts/visualize.py --tracker bytetrack --seq 15 --keyframes 0 50 150 250
"""

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.data.darklabel import CLASSES  # noqa: E402
from pigmot.trackers import list_trackers  # noqa: E402


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Deterministic bright BGR color per track ID."""
    r = (37 * track_id + 80) % 255
    g = (97 * track_id + 120) % 255
    b = (173 * track_id + 60) % 255
    return int(b), int(g), int(r)


def load_tracks_by_frame(
    pred_txt: Path,
) -> Dict[int, List[Tuple[int, float, float, float, float, int]]]:
    """Load MOT predictions keyed by 1-based frame index."""
    by_frame: Dict[int, List[Tuple[int, float, float, float, float, int]]] = defaultdict(list)
    with pred_txt.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            fr = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            cls_id = int(float(parts[7])) - 1 if len(parts) > 7 else -1
            by_frame[fr].append((tid, x, y, w, h, cls_id))
    return by_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize MOT predictions on PIG22 test videos")
    parser.add_argument("--tracker", type=str, required=True, choices=list_trackers())
    parser.add_argument("--seq", type=str, default="15")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PIG22_subset"))
    parser.add_argument("--tracks-dir", type=Path, default=Path("outputs/tracks"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/vis"))
    parser.add_argument("--keyframes", nargs="+", type=int, default=[1, 50, 150, 250])
    parser.add_argument("--trail-len", type=int, default=30)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    import cv2

    video_path = args.dataset_root / "videos" / "test" / args.seq / f"{args.seq}.mp4"
    pred_txt = args.tracks_dir / args.tracker / f"{args.seq}.txt"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")
    if not pred_txt.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_txt}")

    tracks_by_frame = load_tracks_by_frame(pred_txt)
    out_seq_dir = args.out_dir / args.tracker / args.seq
    out_seq_dir.mkdir(parents=True, exist_ok=True)
    keyframe_set = set(args.keyframes)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if not args.no_video:
        out_mp4 = out_seq_dir / f"{args.tracker}_{args.seq}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (width, height))

    history: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=args.trail_len))
    frame_id = 0
    saved_kf = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            for tid, x, y, w, h, cls_id in tracks_by_frame.get(frame_id, []):
                color = _color_for_id(tid)
                x1, y1 = int(round(x)), int(round(y))
                x2, y2 = int(round(x + w)), int(round(y + h))
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                history[tid].append((cx, cy))

                pts = list(history[tid])
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, 2)

                cls_name = CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else "pig"
                label = f"ID:{tid} {cls_name}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                f"{args.tracker} | seq:{args.seq} | frame:{frame_id}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(frame)
            if frame_id in keyframe_set:
                kf_path = out_seq_dir / f"frame_{frame_id:04d}.jpg"
                cv2.imwrite(str(kf_path), frame)
                saved_kf += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    print(f"[VIS:{args.tracker}] seq={args.seq}: {frame_id} 帧渲染完成，保存 {saved_kf} 张关键帧截图至 {out_seq_dir}")


if __name__ == "__main__":
    main()
