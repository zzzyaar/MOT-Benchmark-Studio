"""Unified visualization tool for Word report and PPT screenshots (skeleton).

Draws bounding boxes, behavior labels (eat/lie/other/stand), tracking IDs,
and recent trajectory tails onto test videos and saves selected keyframes.

Usage:
    python scripts/visualize.py --tracker bytetrack --seq 15 --keyframes 0 50 150 250
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.trackers import list_trackers  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize MOT predictions on PIG22 test videos")
    parser.add_argument("--tracker", type=str, required=True, choices=list_trackers())
    parser.add_argument("--seq", type=str, default="15")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PIG22_subset"))
    parser.add_argument("--tracks-dir", type=Path, default=Path("outputs/tracks"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/vis"))
    parser.add_argument("--keyframes", nargs="+", type=int, default=[0, 50, 150, 250])
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    out_seq_dir = args.out_dir / args.tracker / args.seq
    out_seq_dir.mkdir(parents=True, exist_ok=True)
    # TODO: 读取原视频与 outputs/tracks/<tracker>/<seq>.txt，叠加框、行为类别、ID、历史轨迹线
    # 输出带跟踪效果的 mp4 及 args.keyframes 对应截图（用于写入报告与答辩 PPT）
    print(f"[SKELETON] 待实现：可视化 {args.tracker} 在测试视频 {args.seq} 的结果 -> {out_seq_dir}")


if __name__ == "__main__":
    main()
