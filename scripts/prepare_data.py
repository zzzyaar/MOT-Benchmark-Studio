"""Prepare PIG22_subset for YOLO training and MOT evaluation.

Tasks performed:
1. Validate dataset directory structure under ``data/PIG22_subset``.
2. Convert DarkLabel ``videos/test/15~19/*_gt.txt`` into standard MOTChallenge
   ``data/mot_gt/test/<seq>/gt/gt.txt``.
3. Build a YOLO-compatible dataset layout under ``data/yolo/`` (resolving the
   ``images/train/xx/img`` vs ``labels/train/xx`` path mismatch in PIG22_subset)
   and write ``data/pig22_yolo.yaml``.

Usage:
    python scripts/prepare_data.py --dataset-root data/PIG22_subset
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.data.darklabel import CLASSES, convert_darklabel_to_mot  # noqa: E402


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo_layout(
    dataset_root: Path,
    yolo_root: Path,
    train_seqs: list,
    val_seqs: list,
) -> Path:
    """Create standard images/{train,val} and labels/{train,val} layout for YOLO."""
    for split, seqs in [("train", train_seqs), ("val", val_seqs)]:
        for seq in seqs:
            img_dir = dataset_root / "images" / "train" / seq / "img"
            lbl_dir = dataset_root / "labels" / "train" / seq
            if not img_dir.exists() or not lbl_dir.exists():
                raise FileNotFoundError(f"Missing images or labels for seq '{seq}': {img_dir}")
            for img_path in sorted(img_dir.glob("*.jpg")):
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    continue
                _link_or_copy(img_path, yolo_root / "images" / split / img_path.name)
                _link_or_copy(lbl_path, yolo_root / "labels" / split / lbl_path.name)

    yaml_path = dataset_root.parent / "pig22_yolo.yaml"
    yaml_lines = [
        f"path: {yolo_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for idx, name in enumerate(CLASSES):
        yaml_lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PIG22_subset for YOLO & MOT")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/PIG22_subset"))
    parser.add_argument("--mot-gt-dir", type=Path, default=Path("data/mot_gt/test"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--train-seqs", nargs="+", default=["01", "02", "03", "04"])
    parser.add_argument("--val-seqs", nargs="+", default=["05"])
    parser.add_argument("--test-seqs", nargs="+", default=["15", "16", "17", "18", "19"])
    args = parser.parse_args()

    if not args.dataset_root.exists():
        print(
            f"[ERROR] 未找到数据集目录: {args.dataset_root}\n"
            "请先将 PIG22_subset.rar\\PIG22_subset.rar 解压到 data\\PIG22_subset\\",
            file=sys.stderr,
        )
        sys.exit(1)

    total_rows = 0
    for seq in args.test_seqs:
        gt_src = args.dataset_root / "videos" / "test" / seq / f"{seq}_gt.txt"
        gt_dst = args.mot_gt_dir / seq / "gt" / "gt.txt"
        if not gt_src.exists():
            raise FileNotFoundError(f"Missing test gt file: {gt_src}")
        rows = convert_darklabel_to_mot(gt_src, gt_dst)
        total_rows += rows
        print(f"[MOT GT] test/{seq}: {rows} boxes -> {gt_dst}")

    yaml_path = build_yolo_layout(
        args.dataset_root,
        args.yolo_dir,
        args.train_seqs,
        args.val_seqs,
    )
    print(f"[YOLO] 已生成标准训练配置: {yaml_path} (total MOT GT rows={total_rows})")


if __name__ == "__main__":
    main()
