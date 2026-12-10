"""Cache per-frame YOLO detections on test videos 15~19.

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
    parser.add_argument(
        "--agnostic-nms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply class-agnostic NMS so one pig does not get overlapping multi-class boxes",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"未找到检测器权重: {args.weights}，请先运行 train_detector.py")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for seq in args.seqs:
        video_path = args.dataset_root / "videos" / "test" / seq / f"{seq}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(f"Missing test video: {video_path}")

        out_txt = args.out_dir / f"{seq}.txt"
        lines = []
        results = model.predict(
            source=str(video_path),
            conf=args.conf,
            iou=args.iou,
            agnostic_nms=args.agnostic_nms,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
            verbose=False,
        )
        for frame_idx, res in enumerate(results, start=1):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for box, c, cls_id in zip(xyxy, confs, clss):
                lines.append(
                    f"{frame_idx},{box[0]:.2f},{box[1]:.2f},{box[2]:.2f},{box[3]:.2f},{c:.4f},{int(cls_id)}"
                )

        out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"[DET] test/{seq}: {len(lines)} boxes -> {out_txt}")


if __name__ == "__main__":
    main()
