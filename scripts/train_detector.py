"""Train the shared YOLO detector on PIG22_subset.

Usage:
    python scripts/train_detector.py --data data/pig22_yolo.yaml --model weights/yolo11s.pt --epochs 100 --cool-every 10 --cool-seconds 300
"""

import argparse
import shutil
import time
from pathlib import Path


def _register_cooldown_callback(model: object, cool_every: int, cool_seconds: int) -> None:
    if cool_every <= 0 or cool_seconds <= 0:
        return

    import torch

    def _on_fit_epoch_end(trainer: object) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        total_epochs = int(getattr(trainer, "epochs", 0))
        stopping = bool(getattr(trainer, "stop", False))
        if stopping or epoch_num >= total_epochs:
            return
        if epoch_num % cool_every == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"\n[COOL-DOWN] 已完成第 {epoch_num}/{total_epochs} 轮，暂停 {cool_seconds} 秒给笔记本散热...\n",
                flush=True,
            )
            time.sleep(cool_seconds)

    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train shared YOLO detector on PIG22_subset")
    parser.add_argument("--data", type=Path, default=Path("data/pig22_yolo.yaml"))
    parser.add_argument("--model", type=str, default="weights/yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0, help="0 avoids slow Windows DataLoader spawn")
    parser.add_argument("--cache", type=str, default="ram", choices=["ram", "disk", "false"])
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--cool-every", type=int, default=0, help="Sleep every N epochs to let laptop cool (0=off)")
    parser.add_argument("--cool-seconds", type=int, default=300, help="Cooldown sleep seconds")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run from --model last.pt")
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

    if not args.resume and not args.data.exists():
        raise SystemExit(f"未找到 {args.data}，请先运行 python scripts/prepare_data.py")

    cache_val = False if args.cache == "false" else args.cache
    model = YOLO(args.model)
    _register_cooldown_callback(model, args.cool_every, args.cool_seconds)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        cache=cache_val,
        patience=args.patience,
        resume=args.resume,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
    )

    save_dir = getattr(results, "save_dir", None) or getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir is not None:
        best_pt = Path(save_dir) / "weights" / "best.pt"
        if best_pt.exists():
            Path("weights").mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, Path("weights/best.pt"))
            print(f"已自动同步最优权重到 weights/best.pt（来源: {best_pt}）")
            return
    print("训练完成，请将最优权重 best.pt 复制到 weights/best.pt 供全组共用。")


if __name__ == "__main__":
    main()
