"""Unified MOT evaluation script (HOTA, IDF1, MOTA, IDSW, FP, FN).

Compares predictions under ``outputs/tracks/<tracker>/<seq>.txt`` against
``data/mot_gt/test/<seq>/gt/gt.txt`` and prints a Markdown summary table.

Usage:
    python scripts/evaluate.py --tracker bytetrack
    python scripts/evaluate.py --all
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.trackers import list_trackers  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MOT trackers on PIG22_subset test set")
    parser.add_argument("--tracker", type=str, choices=list_trackers())
    parser.add_argument("--all", action="store_true", help="Evaluate all 5 trackers")
    parser.add_argument("--gt-dir", type=Path, default=Path("data/mot_gt/test"))
    parser.add_argument("--tracks-dir", type=Path, default=Path("outputs/tracks"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--seqs", nargs="+", default=["15", "16", "17", "18", "19"])
    parser.add_argument("--iou-thres", type=float, default=0.50)
    args = parser.parse_args()

    targets = list_trackers() if args.all else ([args.tracker] if args.tracker else [])
    if not targets:
        parser.error("请指定 --tracker <name> 或 --all")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # TODO:
    # 1. 使用 motmetrics (mm.utils.compare_to_groundtruth) 计算 IDF1, MOTA, IDSW, FP, FN
    # 2. 若安装 TrackEval，则同时计算标准 HOTA 指标
    # 3. 导出 summary.csv 与 summary.md 便于直接粘贴到 Word 报告和答辩 PPT
    print(f"[SKELETON] 待评测方法: {targets} | GT={args.gt_dir} | Tracks={args.tracks_dir}")


if __name__ == "__main__":
    main()
