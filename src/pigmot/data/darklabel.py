"""Parser and converter for PIG22_subset DarkLabel ground-truth annotations.

Observed DarkLabel format in PIG22_subset (e.g. videos/test/15/15_gt.txt):
    frame_idx,num_objs,id1,x1,y1,x2,y2,cls1,id2,x1,y1,x2,y2,cls2,...
Where:
    - frame_idx is 0-based
    - id is 0-based track ID
    - (x1, y1, x2, y2) are pixel coordinates
    - cls is one of: eat, lie, other, stand

MOTChallenge format (1-based frame and track ID):
    frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

CLASSES = ("eat", "lie", "other", "stand")
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}


@dataclass
class DarkLabelRecord:
    frame_idx: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    label: str

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def class_id(self) -> int:
        return CLASS_TO_ID.get(self.label, -1)


def parse_darklabel_file(gt_path: Path) -> List[DarkLabelRecord]:
    """Parse a DarkLabel xx_gt.txt file into structured records."""
    records: List[DarkLabelRecord] = []
    with gt_path.open("r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            frame_idx = int(parts[0])
            num_objs = int(parts[1])
            expected_len = 2 + num_objs * 6
            if len(parts) < expected_len:
                raise ValueError(
                    f"{gt_path}:{line_num}: expected {expected_len} fields, got {len(parts)}"
                )
            for i in range(num_objs):
                base = 2 + i * 6
                records.append(
                    DarkLabelRecord(
                        frame_idx=frame_idx,
                        track_id=int(parts[base]),
                        x1=float(parts[base + 1]),
                        y1=float(parts[base + 2]),
                        x2=float(parts[base + 3]),
                        y2=float(parts[base + 4]),
                        label=parts[base + 5],
                    )
                )
    return records


def convert_darklabel_to_mot(
    gt_path: Path,
    out_mot_path: Path,
    one_based: bool = True,
    class_offset: int = 1,
) -> int:
    """Convert DarkLabel xx_gt.txt to standard MOTChallenge gt.txt.

    Args:
        gt_path: Input DarkLabel *_gt.txt path.
        out_mot_path: Output MOTChallenge gt.txt path.
        one_based: Convert 0-based frame_idx and track_id to 1-based (standard MOT).
        class_offset: Offset applied to 0-based class_id (default 1 => 1..4).

    Returns:
        Number of bounding-box rows written.
    """
    records = parse_darklabel_file(gt_path)
    out_mot_path.parent.mkdir(parents=True, exist_ok=True)
    offset = 1 if one_based else 0

    lines: List[str] = []
    for r in records:
        frame = r.frame_idx + offset
        tid = r.track_id + offset
        cls_id = (r.class_id + class_offset) if r.class_id >= 0 else -1
        lines.append(
            f"{frame},{tid},{r.x1:.2f},{r.y1:.2f},{r.width:.2f},{r.height:.2f},1,{cls_id},1.0"
        )

    out_mot_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)
