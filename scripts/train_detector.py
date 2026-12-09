"""Train the shared YOLO detector on PIG22_subset (skeleton).

Usage:
    python scripts/train_detector.py --data data/pig22_yolo.yaml --model yolo11s.pt --epochs 100
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train shared YOLO detector on PIG22_subset")
    parser.add_argument("--data", type=Path, default=Path("data/pig22_yolo.yaml"))
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0, help="0 avoids slow Windows DataLoader spawn")
    parser.add_argument("--cache", type=str, default="ram", choices=["ram", "disk", "false"])
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="pig22_yolo")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "未安装 ultralytics，请先在目标虚拟环境中执行: pip install -r requirements.txt"
        ) from exc

    if not args.data.exists():
        raise SystemExit(f"未找到 {args.data}，请先运行 python scripts/prepare_data.py")

    cache_val = False if args.cache == "false" else args.cache
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        cache=cache_val,
        patience=args.patience,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
    )
    print("训练完成，请将最优权重 best.pt 复制到 weights/best.pt 供全组共用。")


if __name__ == "__main__":
    main()
