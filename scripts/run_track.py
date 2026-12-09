"""Unified tracking runner for all 5 MOT algorithms.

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


def run_sequence(
    tracker_name: str,
    video_path: Path,
    det_path: Path,
    out_txt: Path,
    params: Dict[str, object],
) -> int:
    import cv2

    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")
    if not det_path.exists():
        raise FileNotFoundError(
            f"Missing cached detections: {det_path}. Run scripts/export_detections.py first."
        )

    dets_by_frame = load_cached_detections(det_path)
    tracker = get_tracker(tracker_name, params=params)
    tracker.reset()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    mot_lines: List[str] = []
    frame_id = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_id += 1
            frame_dets = dets_by_frame.get(frame_id, [])
            tracks = tracker.update(frame_dets, frame_bgr)
            for trk in tracks:
                mot_lines.append(trk.to_mot_line(frame_id))
    finally:
        cap.release()

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(mot_lines) + ("\n" if mot_lines else ""), encoding="utf-8")
    return len(mot_lines)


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
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    out_tracker_dir = args.out_dir / args.tracker
    out_tracker_dir.mkdir(parents=True, exist_ok=True)

    params = {"device": args.device}
    for seq in args.seqs:
        video_path = args.dataset_root / "videos" / "test" / seq / f"{seq}.mp4"
        det_path = args.det_dir / f"{seq}.txt"
        out_txt = out_tracker_dir / f"{seq}.txt"
        rows = run_sequence(args.tracker, video_path, det_path, out_txt, params)
        print(f"[TRACK:{args.tracker}] test/{seq}: {rows} tracked boxes -> {out_txt}")


if __name__ == "__main__":
    main()
