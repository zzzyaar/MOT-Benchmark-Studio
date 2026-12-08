"""Unified tracking runner for all 5 group members.

Usage:
    python scripts/run_track.py --tracker bytetrack
    python scripts/run_track.py --tracker ocsort --seqs 15 16 17 18 19
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.trackers import Detection, get_tracker, list_trackers  # noqa: E402


def load_cached_detections(det_path: Path) -> Dict[int, List[Detection]]:
    """Load cached detections keyed by 1-based frame index."""
    by_frame: Dict[int, List[Detection]] = {}
    with det_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            frame_s, x1, y1, x2, y2, conf, cls_s = line.split(",")
            frame_id = int(frame_s)
            by_frame.setdefault(frame_id, []).append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    conf=float(conf),
                    class_id=int(cls_s),
                )
            )
    return by_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MOT tracker on PIG22 test videos")
    parser.add_argument(
        "--tracker",
        type=str,
        required=True,
        choices=list_trackers(),
        help="Tracker name assigned to you",
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PIG22_subset"))
    parser.add_argument("--det-dir", type=Path, default=Path("outputs/detections"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tracks"))
    parser.add_argument("--seqs", nargs="+", default=["15", "16", "17", "18", "19"])
    args = parser.parse_args()

    tracker = get_tracker(args.tracker)
    out_tracker_dir = args.out_dir / args.tracker
    out_tracker_dir.mkdir(parents=True, exist_ok=True)

    for seq in args.seqs:
        video_path = args.dataset_root / "videos" / "test" / seq / f"{seq}.mp4"
        det_path = args.det_dir / f"{seq}.txt"
        out_txt = out_tracker_dir / f"{seq}.txt"
        print(f"[TRACK:{args.tracker}] video={video_path}, det={det_path} -> {out_txt}")

        # TODO: 读取 video_path 的视频帧（cv2.VideoCapture）及 det_path 缓存检测框
        # 1. tracker.reset()
        # 2. 对每一帧调用 tracks = tracker.update(dets_for_frame, frame_bgr)
        # 3. 使用 track.to_mot_line(frame_id) 写入 out_txt
        tracker.reset()

    print(f"跟踪完成，结果已输出至 {out_tracker_dir}")


if __name__ == "__main__":
    main()
