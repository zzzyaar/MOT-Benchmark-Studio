"""Unified MOT evaluation script (HOTA, IDF1, MOTA, IDSW, FP, FN).

Compares predictions under ``outputs/tracks/<tracker>/<seq>.txt`` against
``data/mot_gt/test/<seq>/gt/gt.txt`` and exports CSV + Markdown tables.

Usage:
    python scripts/evaluate.py --tracker bytetrack
    python scripts/evaluate.py --all
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.trackers import list_trackers  # noqa: E402


def load_mot_table(txt_path: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Load MOTChallenge txt into {frame_id: (ids_array, tlwh_boxes_array)}."""
    per_frame_ids: Dict[int, List[int]] = defaultdict(list)
    per_frame_boxes: Dict[int, List[List[float]]] = defaultdict(list)
    if not txt_path.exists():
        return {}
    with txt_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            frame_id = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            per_frame_ids[frame_id].append(tid)
            per_frame_boxes[frame_id].append([x, y, w, h])
    return {
        fr: (
            np.asarray(per_frame_ids[fr], dtype=np.int64),
            np.asarray(per_frame_boxes[fr], dtype=np.float64),
        )
        for fr in per_frame_ids
    }


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N,4) and (M,4) arrays in [x,y,w,h] format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1 = boxes_a[:, 0:1]
    ay1 = boxes_a[:, 1:2]
    ax2 = ax1 + np.maximum(0.0, boxes_a[:, 2:3])
    ay2 = ay1 + np.maximum(0.0, boxes_a[:, 3:4])

    bx1 = boxes_b[:, 0][None, :]
    by1 = boxes_b[:, 1][None, :]
    bx2 = bx1 + np.maximum(0.0, boxes_b[:, 2][None, :])
    by2 = by1 + np.maximum(0.0, boxes_b[:, 3][None, :])

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_hota_for_sequences(
    gt_seqs: List[Dict[int, Tuple[np.ndarray, np.ndarray]]],
    pred_seqs: List[Dict[int, Tuple[np.ndarray, np.ndarray]]],
) -> Tuple[float, float, float]:
    """Compute standard HOTA, DetA, AssA across multiple sequences (Luiten et al., 2021)."""
    alphas = np.linspace(0.05, 0.95, 19)
    hota_scores: List[float] = []
    deta_scores: List[float] = []
    assa_scores: List[float] = []

    # Precompute per-sequence, per-frame IoU matrices and unique IDs
    seq_frames = []
    for gt_map, pred_map in zip(gt_seqs, pred_seqs):
        all_frames = sorted(set(gt_map.keys()) | set(pred_map.keys()))
        gt_id_list = sorted({int(gid) for gids, _ in gt_map.values() for gid in gids})
        pred_id_list = sorted({int(pid) for pids, _ in pred_map.values() for pid in pids})
        gt_to_idx = {gid: i for i, gid in enumerate(gt_id_list)}
        pred_to_idx = {pid: i for i, pid in enumerate(pred_id_list)}

        gt_len = np.zeros(len(gt_id_list), dtype=np.int64)
        pred_len = np.zeros(len(pred_id_list), dtype=np.int64)
        frame_data = []
        for fr in all_frames:
            gids, gboxes = gt_map.get(fr, (np.empty(0, dtype=np.int64), np.empty((0, 4))))
            pids, pboxes = pred_map.get(fr, (np.empty(0, dtype=np.int64), np.empty((0, 4))))
            g_idx = np.array([gt_to_idx[int(g)] for g in gids], dtype=np.int64)
            p_idx = np.array([pred_to_idx[int(p)] for p in pids], dtype=np.int64)
            gt_len[g_idx] += 1
            pred_len[p_idx] += 1
            iou = compute_iou_matrix(gboxes, pboxes)
            frame_data.append((g_idx, p_idx, iou))
        seq_frames.append((len(gt_id_list), len(pred_id_list), gt_len, pred_len, frame_data))

    for alpha in alphas:
        total_tp = 0
        total_fp = 0
        total_fn = 0
        ass_iou_sum = 0.0

        for n_gt, n_pred, gt_len, pred_len, frame_data in seq_frames:
            if n_gt == 0 and n_pred == 0:
                continue
            potential = np.zeros((n_gt, n_pred), dtype=np.int64)
            for g_idx, p_idx, iou in frame_data:
                if iou.size == 0:
                    continue
                gi, pi = np.where(iou >= alpha - 1e-12)
                if len(gi) > 0:
                    potential[g_idx[gi], p_idx[pi]] += 1

            denom = gt_len[:, None] + pred_len[None, :] - potential
            global_align = np.where(denom > 0, potential / np.maximum(denom, 1), 0.0)

            tpa = np.zeros((n_gt, n_pred), dtype=np.int64)
            matched_pairs: List[Tuple[int, int]] = []
            for g_idx, p_idx, iou in frame_data:
                ng, np_ = len(g_idx), len(p_idx)
                if ng == 0:
                    total_fp += np_
                    continue
                if np_ == 0:
                    total_fn += ng
                    continue
                score = global_align[np.ix_(g_idx, p_idx)] + 1e-5 * iou
                valid = iou >= alpha - 1e-12
                cost = np.where(valid, -score, 1e6)
                row_ind, col_ind = linear_sum_assignment(cost)
                frame_tp = 0
                for r, c in zip(row_ind, col_ind):
                    if valid[r, c]:
                        g_global = int(g_idx[r])
                        p_global = int(p_idx[c])
                        tpa[g_global, p_global] += 1
                        matched_pairs.append((g_global, p_global))
                        frame_tp += 1
                total_tp += frame_tp
                total_fn += ng - frame_tp
                total_fp += np_ - frame_tp

            for g_global, p_global in matched_pairs:
                tp_count = tpa[g_global, p_global]
                union_count = gt_len[g_global] + pred_len[p_global] - tp_count
                if union_count > 0:
                    ass_iou_sum += tp_count / union_count

        deta = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
        assa = ass_iou_sum / total_tp if total_tp > 0 else 0.0
        hota = float(np.sqrt(deta * assa))
        deta_scores.append(deta)
        assa_scores.append(assa)
        hota_scores.append(hota)

    return float(np.mean(hota_scores)), float(np.mean(deta_scores)), float(np.mean(assa_scores))


def evaluate_tracker(
    tracker: str,
    seqs: List[str],
    gt_dir: Path,
    tracks_dir: Path,
    iou_thres: float,
) -> Dict[str, object]:
    import motmetrics as mm

    accs = []
    names = []
    gt_seq_maps = []
    pred_seq_maps = []

    for seq in seqs:
        gt_path = gt_dir / seq / "gt" / "gt.txt"
        pred_path = tracks_dir / tracker / f"{seq}.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing GT file: {gt_path}")
        if not pred_path.exists():
            raise FileNotFoundError(
                f"Missing tracker output: {pred_path}. Run scripts/run_track.py --tracker {tracker} first."
            )

        gt_map = load_mot_table(gt_path)
        pred_map = load_mot_table(pred_path)
        gt_seq_maps.append(gt_map)
        pred_seq_maps.append(pred_map)

        acc = mm.MOTAccumulator(auto_id=True)
        for fr in sorted(set(gt_map.keys()) | set(pred_map.keys())):
            gids, gboxes = gt_map.get(fr, (np.empty(0, dtype=np.int64), np.empty((0, 4))))
            pids, pboxes = pred_map.get(fr, (np.empty(0, dtype=np.int64), np.empty((0, 4))))
            if len(gboxes) == 0 or len(pboxes) == 0:
                dist = np.empty((len(gboxes), len(pboxes)), dtype=np.float64)
            else:
                iou = compute_iou_matrix(gboxes, pboxes)
                dist = np.where(iou >= iou_thres - 1e-12, 1.0 - iou, np.nan)
            acc.update(gids.tolist(), pids.tolist(), dist)
        accs.append(acc)
        names.append(seq)

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        metrics=["idf1", "mota", "num_switches", "num_false_positives", "num_misses", "precision", "recall"],
        names=names,
        generate_overall=True,
    )
    overall = summary.loc["OVERALL"]
    hota, deta, assa = compute_hota_for_sequences(gt_seq_maps, pred_seq_maps)

    per_seq_rows: List[Dict[str, object]] = []
    for i, seq in enumerate(seqs):
        s_row = summary.loc[seq]
        s_hota, s_deta, s_assa = compute_hota_for_sequences([gt_seq_maps[i]], [pred_seq_maps[i]])
        per_seq_rows.append(
            {
                "Seq": seq,
                "Tracker": tracker,
                "HOTA(%)": round(s_hota * 100.0, 2),
                "DetA(%)": round(s_deta * 100.0, 2),
                "AssA(%)": round(s_assa * 100.0, 2),
                "IDF1(%)": round(float(s_row["idf1"]) * 100.0, 2),
                "MOTA(%)": round(float(s_row["mota"]) * 100.0, 2),
                "IDSW": int(s_row["num_switches"]),
                "FP": int(s_row["num_false_positives"]),
                "FN": int(s_row["num_misses"]),
            }
        )

    return {
        "overall": {
            "Tracker": tracker,
            "HOTA(%)": round(hota * 100.0, 2),
            "DetA(%)": round(deta * 100.0, 2),
            "AssA(%)": round(assa * 100.0, 2),
            "IDF1(%)": round(float(overall["idf1"]) * 100.0, 2),
            "MOTA(%)": round(float(overall["mota"]) * 100.0, 2),
            "IDSW": int(overall["num_switches"]),
            "FP": int(overall["num_false_positives"]),
            "FN": int(overall["num_misses"]),
        },
        "per_seq": per_seq_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MOT trackers on PIG22_subset test set")
    parser.add_argument("--tracker", type=str, choices=list_trackers())
    parser.add_argument("--all", action="store_true", help="Evaluate all available tracker outputs")
    parser.add_argument("--gt-dir", type=Path, default=Path("data/mot_gt/test"))
    parser.add_argument("--tracks-dir", type=Path, default=Path("outputs/tracks"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--seqs", nargs="+", default=["15", "16", "17", "18", "19"])
    parser.add_argument("--iou-thres", type=float, default=0.50)
    args = parser.parse_args()

    if args.all:
        targets = [t for t in list_trackers() if (args.tracks_dir / t).exists()]
        if not targets:
            raise SystemExit(f"在 {args.tracks_dir} 下未找到任何跟踪结果。")
    elif args.tracker:
        targets = [args.tracker]
    else:
        parser.error("请指定 --tracker <name> 或 --all")

    eval_results = [
        evaluate_tracker(t, args.seqs, args.gt_dir, args.tracks_dir, args.iou_thres)
        for t in targets
    ]
    rows = [res["overall"] for res in eval_results]
    per_seq_rows = [row for res in eval_results for row in res["per_seq"]]
    df = pd.DataFrame(rows)
    df_seq = pd.DataFrame(per_seq_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "summary.csv"
    seq_csv_path = args.out_dir / "per_sequence.csv"
    md_path = args.out_dir / "summary.md"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df_seq.to_csv(seq_csv_path, index=False, encoding="utf-8-sig")

    headers = list(df.columns)
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df.iterrows():
        md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    md_text = "\n".join(md_lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n=== PIG22_subset MOT 评测汇总 ===")
    print(md_text)
    print(f"已导出: {csv_path} 和 {md_path}")


if __name__ == "__main__":
    main()
