"""Cache per-frame YOLO detections on test videos 15~19 (skeleton).

Caching detections ensures all 5 MOT algorithms receive identical bounding
boxes for a strictly fair comparison.

Output format per line in ``outputs/detections/<seq>.txt``:
    frame_1based,x1,y1,x2,y2,conf,class_id

Usage:
    python scripts/export_detections.py --weights weights/best.pt
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export cached detections on PIG22 test videos")
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PIG22_subset"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/detections"))
    parser.add_argument("--seqs", nargs="+", default=["15", "16", "17", "18", "19"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    # TODO: 使用 ultralytics.YOLO(args.weights) 逐帧推理 videos/test/<seq>/<seq>.mp4
    # 将每帧预测保存为 frame_1based,x1,y1,x2,y2,conf,class_id 到 args.out_dir / f"{seq}.txt"
    print(
        f"[SKELETON] 待实现：加载 {args.weights} 对测试视频 {args.seqs} 推理并导出至 {args.out_dir}"
    )


if __name__ == "__main__":
    main()
