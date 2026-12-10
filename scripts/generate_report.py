"""Generate charts and the comprehensive Word experiment report (.docx).

Usage:
    python scripts/generate_report.py
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement, parse_xml  # noqa: E402
from docx.oxml.ns import nsdecls, qn  # noqa: E402
from docx.shared import Cm, Inches, Pt, RGBColor  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "outputs" / "report_assets"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
DET_DIR = REPO_ROOT / "outputs" / "detections"
OUT_DOCX = REPO_ROOT / "综合实验报告_群养生猪行为识别与多目标跟踪对比实验.docx"

TRACKER_DISPLAY: Dict[str, str] = {
    "tracktrack": "TrackTrack",
    "botsort": "BoT-SORT",
    "bytetrack": "ByteTrack",
    "ocsort": "OC-SORT",
    "deepsort": "DeepSORT",
}


def load_eval_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_path = METRICS_DIR / "summary.csv"
    per_seq_path = METRICS_DIR / "per_sequence.csv"
    if not summary_path.exists() or not per_seq_path.exists():
        raise FileNotFoundError("Missing outputs/metrics/summary.csv or per_sequence.csv. Run evaluate.py --all first.")
    df_sum = pd.read_csv(summary_path)
    df_seq = pd.read_csv(per_seq_path)
    df_sum = df_sum.sort_values(by="HOTA(%)", ascending=False).reset_index(drop=True)
    return df_sum, df_seq


def count_cached_detections() -> int:
    total = 0
    for seq in ["15", "16", "17", "18", "19"]:
        p = DET_DIR / f"{seq}.txt"
        if p.exists():
            total += sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
    return total


def build_benchmark_chart(out_path: Path, df_sum: pd.DataFrame) -> None:
    """Plot overall HOTA/IDF1/MOTA and IDSW comparison across the 5 trackers."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    trackers = [TRACKER_DISPLAY.get(str(t), str(t)) for t in df_sum["Tracker"]]
    hota = df_sum["HOTA(%)"].astype(float).tolist()
    idf1 = df_sum["IDF1(%)"].astype(float).tolist()
    mota = df_sum["MOTA(%)"].astype(float).tolist()
    idsw = df_sum["IDSW"].astype(int).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(trackers))
    w = 0.25
    b1 = ax1.bar(x - w, hota, width=w, label="HOTA (%)", color="#2B6CB0")
    b2 = ax1.bar(x, idf1, width=w, label="IDF1 (%)", color="#2F855A")
    b3 = ax1.bar(x + w, mota, width=w, label="MOTA (%)", color="#D97706")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.0,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_title("5 种跟踪算法综合精度指标对比 (越高越好)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(trackers, fontsize=9.5)
    ax1.set_ylim(0, 98)
    ax1.set_ylabel("百分比 (%)", fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    colors_idsw = ["#2B6CB0", "#2F855A", "#D97706", "#DC2626", "#991B1B"]
    b_id = ax2.bar(x, idsw, width=0.52, color=colors_idsw)
    for bar in b_id:
        val = int(bar.get_height())
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 10,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_title("身份切换次数 IDSW 对比 (越低越稳定)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(trackers, fontsize=9.5)
    ax2.set_ylim(0, max(idsw + [100]) * 1.16)
    ax2.set_ylabel("切换次数 (次)", fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_vis_collage(out_path: Path, df_sum: pd.DataFrame, df_seq: pd.DataFrame, seq: str = "15", frame_name: str = "frame_0150.jpg") -> None:
    """Create a 3x2 labeled comparison grid from the 5 trackers' keyframe screenshots."""
    seq_rows = {str(r["Tracker"]): r for _, r in df_seq[df_seq["Seq"].astype(str) == seq].iterrows()}
    sum_rows = {str(r["Tracker"]): r for _, r in df_sum.iterrows()}
    items = []
    for key in df_sum["Tracker"].astype(str).tolist():
        r_seq = seq_rows[key]
        disp = TRACKER_DISPLAY.get(key, key)
        if key == "tracktrack":
            disp = "TrackTrack (CVPR 2025)"
        title = f"{disp} - HOTA {float(r_seq['HOTA(%)']):.2f}% (IDSW={int(r_seq['IDSW'])})"
        items.append((title, REPO_ROOT / "outputs" / "vis" / key / seq / frame_name))
    tiles = []
    target_w, target_h = 840, 316
    for title, img_path in items:
        # 用 np.fromfile + imdecode 读取，兼容含中文的 Windows 路径
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Missing visualization image: {img_path}")
        resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        banner = np.full((42, target_w, 3), 245, dtype=np.uint8)
        cv2.putText(banner, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)
        tiles.append(np.vstack([banner, resized]))

    top1_row = df_sum.iloc[0]
    min_idsw_row = df_sum.loc[df_sum["IDSW"].astype(int).idxmin()]
    top1_name = TRACKER_DISPLAY.get(str(top1_row["Tracker"]), str(top1_row["Tracker"]))
    min_idsw_name = TRACKER_DISPLAY.get(str(min_idsw_row["Tracker"]), str(min_idsw_row["Tracker"]))

    # 6th info tile
    info = np.full_like(tiles[0], 250)
    cv2.putText(info, f"Test Video {seq} | Frame 150", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 64, 175), 2, cv2.LINE_AA)
    cv2.putText(info, "Shared Detector: YOLO11s (agnostic_nms)", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(info, "Classes: eat / lie / other / stand", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(info, f"Top-1 Overall: {top1_name} ({float(top1_row['HOTA(%)']):.2f}% HOTA)", (40, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (22, 101, 52), 2, cv2.LINE_AA)
    cv2.putText(info, f"Lowest IDSW: {min_idsw_name} ({int(min_idsw_row['IDSW'])} switches)", (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (22, 101, 52), 2, cv2.LINE_AA)
    tiles.append(info)

    pad = 12
    row1 = np.hstack([tiles[0], np.full((tiles[0].shape[0], pad, 3), 255, dtype=np.uint8), tiles[1]])
    row2 = np.hstack([tiles[2], np.full((tiles[0].shape[0], pad, 3), 255, dtype=np.uint8), tiles[3]])
    row3 = np.hstack([tiles[4], np.full((tiles[0].shape[0], pad, 3), 255, dtype=np.uint8), tiles[5]])
    vpad = np.full((pad, row1.shape[1], 3), 255, dtype=np.uint8)
    grid = np.vstack([row1, vpad, row2, vpad, row3])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.png', grid)[1].tofile(str(out_path))


def set_run_font(run, font_zh: str = "宋体", font_en: str = "Times New Roman", size_pt: float = 10.5, bold: bool = False, color: RGBColor = None) -> None:
    run.font.name = font_en
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), font_zh)
    rFonts.set(qn("w:ascii"), font_en)
    rFonts.set(qn("w:hAnsi"), font_en)


def add_p(doc: Document, text: str = "", space_before: float = 2, space_after: float = 4, indent_first_line: bool = True, align=WD_ALIGN_PARAGRAPH.LEFT, bold: bool = False, size_pt: float = 10.5, font_zh: str = "宋体", color: RGBColor = None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.25
    if indent_first_line and align == WD_ALIGN_PARAGRAPH.LEFT:
        pf.first_line_indent = Cm(0.74)
    if text:
        run = p.add_run(text)
        set_run_font(run, font_zh=font_zh, size_pt=size_pt, bold=bold, color=color)
    return p


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.keep_with_next = True
    if level == 1:
        pf.space_before = Pt(14)
        pf.space_after = Pt(6)
        size = 15
        color = RGBColor(0x1E, 0x3A, 0x8A)
    elif level == 2:
        pf.space_before = Pt(10)
        pf.space_after = Pt(4)
        size = 12.5
        color = RGBColor(0x1F, 0x29, 0x37)
    else:
        pf.space_before = Pt(6)
        pf.space_after = Pt(2)
        size = 11
        color = RGBColor(0x37, 0x41, 0x51)
    run = p.add_run(text)
    set_run_font(run, font_zh="黑体", font_en="Arial", size_pt=size, bold=True, color=color)


def add_bullet(doc: Document, prefix_bold: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    r1 = p.add_run(prefix_bold)
    set_run_font(r1, font_zh="黑体", size_pt=10.5, bold=True)
    r2 = p.add_run(body)
    set_run_font(r2, font_zh="宋体", size_pt=10.5, bold=False)


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths_cm: List[float],
    bold_rows: Tuple[int, ...] = (),
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Set clean grid borders
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D1D5DB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Header row
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "E8EEF9")
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, font_zh="黑体", size_pt=9.5, bold=True, color=RGBColor(0x1E, 0x3A, 0x8A))

    # Data rows
    for i, row_vals in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        is_highlight = i in bold_rows
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        if is_highlight:
            bg = "EFF6FF"
        for j, val in enumerate(row_vals):
            cell = row_cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 or len(val) < 12 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            set_run_font(r, font_zh="宋体", size_pt=9.0, bold=is_highlight)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.0) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure for report: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    r = p_cap.add_run(caption)
    set_run_font(r, font_zh="楷体", size_pt=9.5, bold=False, color=RGBColor(0x4B, 0x55, 0x63))


def build_docx(chart_path: Path, vis_grid_path: Path, df_sum: pd.DataFrame, df_seq: pd.DataFrame, det_total: int) -> None:
    doc = Document()
    by_trk = {str(r["Tracker"]): r for _, r in df_sum.iterrows()}
    trk_tt = by_trk["tracktrack"]
    trk_bot = by_trk["botsort"]
    trk_byte = by_trk["bytetrack"]
    trk_oc = by_trk["ocsort"]
    trk_deep = by_trk["deepsort"]

    # A4 page setup
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.4)

    # Header & footer
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr.add_run("《农业大数据分析》综合实验报告 | 群养生猪行为识别与多目标跟踪对比")
    set_run_font(rh, font_zh="宋体", size_pt=8.5, color=RGBColor(0x6B, 0x72, 0x80))

    # Title block
    p_course = add_p(doc, "《农业大数据分析》课程综合实验报告", space_before=10, space_after=4, indent_first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size_pt=13, font_zh="黑体", color=RGBColor(0x37, 0x41, 0x51))
    _ = p_course
    add_p(doc, "基于 YOLO11s 与五种多目标跟踪算法的\n群养生猪行为识别与跟踪对比实验", space_before=6, space_after=10, indent_first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size_pt=18, font_zh="黑体", color=RGBColor(0x1E, 0x3A, 0x8A))
    add_p(doc, "小组成员（5人）：黄检法、张言富、赖铠斌、冯煜明、杨济华    实验日期：2026年12月", space_before=2, space_after=10, indent_first_line=False, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=10.5, font_zh="宋体")

    # Abstract
    p_abs = doc.add_paragraph()
    p_abs.paragraph_format.space_before = Pt(4)
    p_abs.paragraph_format.space_after = Pt(6)
    p_abs.paragraph_format.line_spacing = 1.25
    r_ab1 = p_abs.add_run("摘要：")
    set_run_font(r_ab1, font_zh="黑体", size_pt=10.5, bold=True)
    r_ab2 = p_abs.add_run(
        "针对规模化群养生猪养殖场景中人工观察耗时费力、个体遮挡频繁及外观高度相似导致身份编号（ID）易跳变的问题，"
        "本实验基于 PIG22_subset 俯拍群养生猪视频数据集，构建了“共享目标检测器 + 多目标跟踪算法对比”的端到端实验框架。"
        "检测阶段选用 YOLO11s 模型，在 4 段训练视频（1200 帧）与 1 段验证视频（300 帧）上完成生猪进食（eat）、躺卧（lie）、"
        "站立（stand）及其他（other）4 类行为检测训练，在验证集上取得 mAP@0.5 = 74.4%、mAP@0.5:0.95 = 57.2% 的检测性能，"
        "并在测试集推理导出阶段启用跨类别非极大值抑制（agnostic_nms=True）消除单猪多框重复预测。"
        f"在此基础上，全组使用同一份测试集缓存检测框（5 段测试视频 15~19，共 1500 帧、{det_total} 个检测框与 19500 个真值目标框），"
        "公平对比了 ByteTrack、TrackTrack（CVPR 2025）、OC-SORT、BoT-SORT 与 DeepSORT 五种主流多目标跟踪算法。"
        f"实验结果表明：启用跨类别 NMS 消除单猪重复框后，全部 5 种算法性能均有显著提升，其中 OC-SORT 以观测中心修正遮挡漂移取得最高综合精度（HOTA = {float(trk_oc['HOTA(%)']):.2f}%，IDF1 = {float(trk_oc['IDF1(%)']):.2f}%，MOTA = {float(trk_oc['MOTA(%)']):.2f}%，IDSW = {int(trk_oc['IDSW'])}）；"
        f"TrackTrack（CVPR 2025）紧随其后并取得全场最低的身份切换次数（HOTA = {float(trk_tt['HOTA(%)']):.2f}%，IDF1 = {float(trk_tt['IDF1(%)']):.2f}%，IDSW = {int(trk_tt['IDSW'])}）；"
        f"BoT-SORT 误检数最低（FP = {int(trk_bot['FP'])}，HOTA = {float(trk_bot['HOTA(%)']):.2f}%）；ByteTrack 表现稳健（HOTA = {float(trk_byte['HOTA(%)']):.2f}%）；"
        f"而依赖通用外观特征（MobileNet ReID）的 DeepSORT 在外观同质化严重的生猪俯拍场景下仍存在最多身份跳变（IDSW = {int(trk_deep['IDSW'])}，HOTA = {float(trk_deep['HOTA(%)']):.2f}%）。"
        "本实验验证了基于轨迹视角关联与两阶段运动匹配的算法在群养生猪自动监测中的优势与可行性。"
    )
    set_run_font(r_ab2, font_zh="宋体", size_pt=10.0)

    p_kw = add_p(doc, "", space_before=0, space_after=8, indent_first_line=False)
    rk1 = p_kw.add_run("关键词：")
    set_run_font(rk1, font_zh="黑体", size_pt=10.0, bold=True)
    rk2 = p_kw.add_run("群养生猪；行为识别；多目标跟踪；YOLO11s；TrackTrack；BoT-SORT；ByteTrack；OC-SORT；DeepSORT")
    set_run_font(rk2, font_zh="宋体", size_pt=10.0)

    # Section 1
    add_heading(doc, "1. 实验目的与背景", level=1)
    add_p(
        doc,
        "在现代生猪精准养殖中，猪只的日常行为（如进食、躺卧、站立等）直接反映个体健康状况、采食规律与环境应激水平。"
        "传统的视频人工巡检不仅成本高，而且无法做到全天候个体级统计；穿戴式传感器则容易引发猪只应激或脱落损坏。"
        "基于计算机视觉的非接触式自动监测技术已成为智慧畜牧领域的研究热点。"
    )
    add_p(
        doc,
        "然而，实际猪舍俯拍监控场景存在密集贴靠遮挡、猪只体色与体型高度同质化、光照不均以及频繁躺卧/起身姿态变化等难点，"
        "单一目标检测器只能输出逐帧离散边框，无法维持同一头猪跨帧连续的身份编号（ID）。"
        "为此，本次综合实验采用“基于检测的跟踪（Tracking-by-Detection）”范式，在统一训练集与共享 YOLO11s 检测器的前提下，"
        "系统性地对比 5 种代表性多目标跟踪算法（ByteTrack、TrackTrack、OC-SORT、BoT-SORT、DeepSORT）在群养生猪行为跟踪任务上的精度、稳定性与适用性。"
    )

    # Section 2
    add_heading(doc, "2. 数据集、实验环境与评价指标", level=1)
    add_heading(doc, "2.1 数据集介绍与预处理", level=2)
    add_p(
        doc,
        "实验采用课程提供的 PIG22_subset 群养生猪监控视频数据集（俯拍固定机位，分辨率 2688×1012 像素），包含 4 个行为类别："
        "eat（进食，id=0）、lie（躺卧，id=1）、other（其他，id=2）和 stand（站立，id=3）。"
        "数据集共包含 10 段独立视频片段，严格划分为 5 段训练视频（01~05）与 5 段测试视频（15~19），数据无泄漏："
    )
    add_bullet(doc, "检测器训练与验证集：", "原始压缩包已从 01~05 号训练视频每段抽取 300 帧，共 1500 张 JPG 图像及对应 YOLO 格式标签。本实验选用 01~04 号共 1200 张作为训练集，05 号共 300 张作为验证集（共含 2100 个验证标注框）。")
    add_bullet(doc, "多目标跟踪测试集：", "15~19 号 5 段测试视频（每段 300 帧，总计 1500 帧），每段均附有 DarkLabel 逐帧真实轨迹标注（xx_gt.txt），合计包含 19500 个真值目标框。")
    add_bullet(doc, "格式规范化与路径修复：", "原始数据集中图片位于 images/train/xx/img/，而标签位于 labels/train/xx/，直接训练会导致 YOLO 无法匹配标签；且 DarkLabel 真值为 0-based 的单行多目标格式。实验编写了 prepare_data.py 脚本，自动重组标准 YOLO 目录并把测试集真值统一转换为 1-based 标准 MOTChallenge gt.txt 格式。")

    add_heading(doc, "2.2 软硬件实验平台", level=2)
    add_styled_table(
        doc,
        headers=["配置项", "规格与版本说明"],
        rows=[
            ["操作系统与硬件", "Windows 11；NVIDIA GeForce RTX 3060 Laptop GPU（6 GB 显存）；31.8 GB 系统内存"],
            ["编程语言与深度学习框架", "Python 3.12.14；PyTorch 2.5.1+cu121；Torchvision 0.20.1+cu121"],
            ["目标检测与视觉库", "Ultralytics 8.4.231（YOLO11s）；OpenCV 4.11.0"],
            ["多目标跟踪实现库", "BoxMOT 26.0.0（ByteTrack / BoT-SORT / OC-SORT）；deep-sort-realtime 1.3.2（DeepSORT）；TrackTrack（CVPR 2025 官方开源实现）"],
            ["指标评测库", "motmetrics 1.4.0（IDF1 / MOTA / IDSW / FP / FN）与自研标准 HOTA 计算模块（19 个 IoU 阈值均值）"],
        ],
        col_widths_cm=[5.0, 11.2],
    )

    add_heading(doc, "2.3 评价指标体系", level=2)
    add_p(
        doc,
        "仿照参考文献《群养生猪行为识别与目标跟踪的自动监测》的评估体系，本实验从目标检测和多目标跟踪两个阶段全面评价算法性能："
    )
    add_bullet(doc, "目标检测评价指标（IoU=0.5）：", "采用精确率（Precision, P）、召回率（Recall, R）、F1 分数（F1-score）、mAP@0.5 以及更严格的多阈值平均精度 mAP@0.5:0.95。其中 P 衡量预测框的准确性，R 反映生猪目标的检出能力，mAP@0.5 与 mAP@0.5:0.95 综合衡量 4 类生猪行为的整体检测与定位精度。")
    add_bullet(doc, "高阶跟踪精度（HOTA / DetA / AssA）：", "HOTA（Higher Order Tracking Accuracy）在 0.05~0.95 共 19 个 IoU 阈值上联合评估检测精度（DetA）与数据关联精度（AssA），计算公式为 HOTA = sqrt(DetA × AssA)，能够均衡反映“找得准”和“跟得稳”两方面能力，是目前最核心的 MOT 综合指标。")
    add_bullet(doc, "身份 F1 分数（IDF1）：", "衡量跟踪器在整个视频序列中保持同一头猪 ID 一致性的能力，综合考虑了身份准确率和召回率，数值越高说明长时轨迹身份越不容易混串。")
    add_bullet(doc, "多目标跟踪准确度（MOTA）与误/漏检（FP/FN）：", "MOTA = 1 - (FP + FN + IDSW) / GT，综合扣除了误检（FP）、漏检（FN）和身份切换（IDSW）的惩罚，反映整体帧级跟踪准确度。")
    add_bullet(doc, "身份切换次数（IDSW）：", "同一头真实生猪在连续帧中被赋予不同预测 ID 的次数。该指标越低，说明跟踪器在猪只遮挡、贴靠与运动过程中越稳定。")

    # Section 3
    add_heading(doc, "3. 实验设计与五种跟踪算法原理", level=1)
    add_heading(doc, "3.1 总体实验流程（统一检测器对比架构）", level=2)
    add_p(
        doc,
        "为保证 5 种多目标跟踪算法对比的绝对公平性，本实验将检测与跟踪解耦：首先使用 01~04 训练集与 05 验证集训练一个共享的 YOLO11s 行为检测器；"
        f"随后在 15~19 号测试视频上以统一阈值（conf = 0.25，iou = 0.50，agnostic_nms = True，imgsz = 640）推理并缓存每帧检测框与行为类别（总计 {det_total} 个检测框，"
        "跨类别 NMS 有效消除了同一头猪在多行为置信度相近时产生重叠双框的干扰）；"
        "最后 5 种跟踪算法读取完全相同的逐帧检测输入运行跟踪，输出标准 MOTChallenge 格式预测文件并统一进行评测与可视化。"
    )

    add_heading(doc, "3.2 共享目标检测器设置（YOLO11s）", level=2)
    add_p(
        doc,
        "选用 Ultralytics YOLO11s 预训练权重进行微调，输入分辨率 imgsz=640，批大小 batch=16，优化器采用自动选择的 AdamW（初始学习率 lr0=0.00125，动量 0.9），"
        "最大训练轮数设为 100 轮并开启早停机制（patience=25）。针对笔记本 6GB 显存散热限制，在训练脚本中加入了每 10 轮清空显存并冷却休息 300 秒的回调保护，"
        "并将数据缓存至内存（cache=ram, workers=0）以消除 Windows 多进程数据加载瓶颈。最终模型在第 48 轮触发早停（总耗时 58 分 33 秒），自动保存第 23 轮最优权重 best.pt。"
    )

    add_heading(doc, "3.3 五种多目标跟踪算法核心机理与参数设置", level=2)
    add_bullet(doc, "1) DeepSORT（2017，运动 + ReID 外观级联匹配）：", "在经典 SORT（卡尔曼滤波 + IoU 匹配）的基础上引入深度外观重识别（ReID）特征与级联匹配机制，融合马氏距离运动门控与余弦特征距离。本实验采用 deep-sort-realtime（MobileNet 外观编码器，GPU 提取特征），设置 n_init=3、max_age=30、max_iou_distance=0.7、max_cosine_distance=0.2。")
    add_bullet(doc, "2) ByteTrack（ECCV 2022，高低分框两阶段关联）：", "摒弃耗时的外观 ReID 网络，提出“保留低置信度检测框”的两阶段关联策略：第一阶段使用高分框匹配活跃轨迹，第二阶段利用低分框对遮挡导致置信度下降的失配轨迹进行二次挽回。本实验参数：min_conf=0.10、track_thresh=0.45、match_thresh=0.80、iou_threshold=0.30、max_age=30、min_hits=3。")
    add_bullet(doc, "3) BoT-SORT（2022，融合相机运动补偿与改进滤波）：", "在 ByteTrack 基础上改进卡尔曼滤波状态向量（直接估计边界框宽高），并引入稀疏光流相机运动补偿（CMC）。结合猪圈场景外观高度相似特性，关闭外部人体 ReID 权重（use_embeddings=False）并启用 CMC（use_cmc=True），设置 det_thresh=0.25、track_high_thresh=0.50、track_low_thresh=0.10、new_track_thresh=0.60。")
    add_bullet(doc, "4) OC-SORT（CVPR 2023，以观测为中心纠正遮挡漂移）：", "针对目标遮挡期间卡尔曼滤波纯预测误差累积问题，提出观测中心重更新（ORU）、观测中心动量（OCM）与观测中心恢复（OCR）策略，直接利用遮挡前后真实观测插值修正运动轨迹。本实验参数：det_thresh=0.25、iou_threshold=0.30、max_age=30、min_hits=3、delta_t=3。")
    add_bullet(doc, "5) TrackTrack（CVPR 2025，以轨迹为中心的主动关联与初始化）：", "改变传统全局对称二分匹配的思路，提出基于轨迹视角的关联（TPA），让每条已有轨迹主动从候选及冗余检测中挑选最小代价匹配以克服遮挡；同时提出轨迹感知初始化（TAI），抑制与现有活跃轨迹高度重叠的框生成虚假新轨迹，大幅压低 IDSW。本实验接入官方实现并关闭固定机位 CMC，核心参数：det_thr=0.45、init_thr=0.50、tai_thr=0.55、match_thr=0.70、penalty_p=0.20、penalty_q=0.40、min_len=3。")

    # Section 4
    add_heading(doc, "4. 实验结果与对比分析", level=1)
    add_heading(doc, "4.1 YOLO11s 目标检测器训练与验证结果", level=2)
    add_p(
        doc,
        "YOLO11s 检测器在验证集（05 号视频，300 帧、2100 个生猪实例）上取得最优整体指标：Precision = 64.0%，Recall = 79.6%，"
        "mAP@0.5 = 74.4%，mAP@0.5:0.95 = 57.2%，单帧 GPU 推理耗时仅 3.1 ms，完全满足实时跟踪需求。各类别验证结果如表 1 所示："
    )
    add_styled_table(
        doc,
        headers=["行为类别", "图像数", "实例数", "Precision(%)", "Recall(%)", "mAP@0.5(%)", "mAP@0.5:0.95(%)"],
        rows=[
            ["全部类别 (all)", "300", "2100", "64.0", "79.6", "74.4", "57.2"],
            ["eat（进食）", "182", "300", "67.6", "99.7", "88.2", "61.8"],
            ["lie（躺卧）", "203", "403", "71.9", "98.3", "96.9", "84.9"],
            ["stand（站立）", "300", "1215", "93.6", "70.5", "91.7", "68.1"],
            ["other（其他）", "182", "182", "23.1", "50.0", "20.8", "13.9"],
        ],
        col_widths_cm=[3.2, 1.8, 1.8, 2.3, 2.1, 2.4, 2.6],
        bold_rows=(0,),
    )
    add_p(
        doc,
        "从表 1 与图 1、图 2 可见，模型在躺卧（lie，mAP@0.5=96.9%）、站立（stand，91.7%）和进食（eat，88.2%）三大核心行为上表现优异；"
        "而 other 类别精度偏低（20.8%），主要原因是 05 号单视频验证集中 other 样本较少且包含大量站立与躺卧间的模糊过渡姿态，容易与 stand/lie 产生混淆（见图 2 混淆矩阵）。"
    )
    add_figure(doc, REPO_ROOT / "runs" / "detect" / "pig22_yolo" / "results.png", "图 1  YOLO11s 训练与验证损失及 mAP 变化曲线（第 23 轮最优，第 48 轮早停）", width_inches=6.1)
    add_figure(doc, REPO_ROOT / "runs" / "detect" / "pig22_yolo" / "BoxPR_curve.png", "图 2  YOLO11s 验证集各类别 Precision-Recall（PR）曲线", width_inches=5.2)
    add_figure(doc, REPO_ROOT / "runs" / "detect" / "pig22_yolo" / "confusion_matrix_normalized.png", "图 3  YOLO11s 验证集行为分类归一化混淆矩阵", width_inches=5.2)

    add_heading(doc, "4.2 五种多目标跟踪算法总体定量对比", level=2)
    add_p(
        doc,
        "在共享 YOLO11s 缓存检测结果下，5 种算法在全部 5 段测试视频（15~19，共计 1500 帧、19500 个真值边界框）上的总体评价结果如表 2 与图 4 所示："
    )
    table2_rows = [
        [
            TRACKER_DISPLAY.get(str(r["Tracker"]), str(r["Tracker"])),
            f"{float(r['HOTA(%)']):.2f}",
            f"{float(r['DetA(%)']):.2f}",
            f"{float(r['AssA(%)']):.2f}",
            f"{float(r['IDF1(%)']):.2f}",
            f"{float(r['MOTA(%)']):.2f}",
            str(int(r["IDSW"])),
            str(int(r["FP"])),
            str(int(r["FN"])),
        ]
        for _, r in df_sum.iterrows()
    ]
    add_styled_table(
        doc,
        headers=["跟踪算法", "HOTA(%)", "DetA(%)", "AssA(%)", "IDF1(%)", "MOTA(%)", "IDSW", "FP", "FN"],
        rows=table2_rows,
        col_widths_cm=[2.6, 1.7, 1.7, 1.7, 1.7, 1.7, 1.5, 1.7, 1.9],
        bold_rows=(0, 1),
    )
    add_figure(doc, chart_path, "图 4  五种多目标跟踪算法总体指标（HOTA / IDF1 / MOTA）与身份切换（IDSW）对比", width_inches=6.2)

    oc_hota_diff = float(trk_oc["HOTA(%)"]) - float(trk_deep["HOTA(%)"])
    oc_idf1_diff = float(trk_oc["IDF1(%)"]) - float(trk_deep["IDF1(%)"])
    oc_mota_diff = float(trk_oc["MOTA(%)"]) - float(trk_deep["MOTA(%)"])
    add_p(doc, "结合表 2 与图 4 可以得出以下关键实验结论：")
    add_bullet(
        doc,
        "1) 跨类别 NMS（agnostic_nms=True）对多行为检测+跟踪至关重要：",
        f"生猪进食与站立外观相近，未启用跨类别 NMS 时 15~19 测试集产生 19650 个检测框（含 2265 对同猪多类别重叠框）；启用 agnostic_nms=True 后输出精简为 {det_total} 个唯一猪只框（重叠对清零），"
        "直接大幅消除了跟踪器重复建轨和虚警，5 种方法 HOTA 全部上升（其中 OC-SORT 由 57.56% 跃升至 72.05%，DeepSORT 由 54.42% 跃升至 62.90%）。",
    )
    add_bullet(
        doc,
        "2) OC-SORT 与 TrackTrack 稳居第一梯队：",
        f"消除同猪重复框干扰后，OC-SORT 依靠观测中心重更新与动量匹配（ORU/OCM/OCR）取得最高综合指标（HOTA={float(trk_oc['HOTA(%)']):.2f}%、IDF1={float(trk_oc['IDF1(%)']):.2f}%、MOTA={float(trk_oc['MOTA(%)']):.2f}%），"
        f"分别高出 DeepSORT {oc_hota_diff:.2f}、{oc_idf1_diff:.2f} 和 {oc_mota_diff:.2f} 个百分点；TrackTrack 综合指标紧随其后（HOTA={float(trk_tt['HOTA(%)']):.2f}%、MOTA={float(trk_tt['MOTA(%)']):.2f}%），"
        f"并凭借轨迹视角关联（TPA）和轨迹感知初始化（TAI）取得了全场最低的身份切换次数（IDSW = {int(trk_tt['IDSW'])} 次）。",
    )
    add_bullet(
        doc,
        "3) BoT-SORT 误检控制最佳，ByteTrack 具备稳健基线能力：",
        f"BoT-SORT 凭借改进宽高尺度滤波与较高新建轨门限取得全场最低误检（FP={int(trk_bot['FP'])}、IDSW={int(trk_bot['IDSW'])}、HOTA={float(trk_bot['HOTA(%)']):.2f}%）；"
        f"ByteTrack 无需外观网络即达到 {float(trk_byte['HOTA(%)']):.2f}% HOTA 与 {float(trk_byte['IDF1(%)']):.2f}% IDF1（IDSW={int(trk_byte['IDSW'])}），两阶段高低分框关联性价比突出。",
    )
    add_bullet(
        doc,
        "4) DeepSORT 在俯拍同质群体上的外观特征局限：",
        f"尽管去重后 DeepSORT 的 HOTA 提升至 {float(trk_deep['HOTA(%)']):.2f}%、MOTA 达 {float(trk_deep['MOTA(%)']):.2f}%，但 IDSW 仍高达 {int(trk_deep['IDSW'])} 次（明显高于其余 4 种无外貌/运动优先算法），"
        "再次验证了通用 ImageNet/MobileNet 外观嵌入难以区分体色高度同质化的白色/花斑生猪，强行引入余弦距离反而会在密集贴靠时造成身份混淆。",
    )

    add_heading(doc, "4.3 五段测试视频（15~19）分场景性能对比", level=2)
    add_p(
        doc,
        "为进一步分析不同视频密度与遮挡程度对各跟踪器表现的影响，表 3 给出了 5 种算法在 15~19 号每个测试视频上的细粒度结果：",
    )
    seq_gt_counts = {"15": 2100, "16": 4500, "17": 4800, "18": 3900, "19": 4200}
    tracker_order = df_sum["Tracker"].astype(str).tolist()
    table3_rows: List[List[str]] = []
    bold_idx: List[int] = []
    for seq in ["15", "16", "17", "18", "19"]:
        sub = df_seq[df_seq["Seq"].astype(str) == seq].copy()
        best_hota = float(sub["HOTA(%)"].max())
        sub_map = {str(r["Tracker"]): r for _, r in sub.iterrows()}
        for trk_key in tracker_order:
            sr = sub_map[trk_key]
            row_idx = len(table3_rows)
            if float(sr["HOTA(%)"]) >= best_hota - 1e-9:
                bold_idx.append(row_idx)
            table3_rows.append(
                [
                    f"{seq} ({seq_gt_counts[seq]}框)",
                    TRACKER_DISPLAY.get(trk_key, trk_key),
                    f"{float(sr['HOTA(%)']):.2f}",
                    f"{float(sr['IDF1(%)']):.2f}",
                    f"{float(sr['MOTA(%)']):.2f}",
                    str(int(sr["IDSW"])),
                    str(int(sr["FP"])),
                    str(int(sr["FN"])),
                ]
            )
    add_styled_table(
        doc,
        headers=["测试视频", "跟踪算法", "HOTA(%)", "IDF1(%)", "MOTA(%)", "IDSW", "FP", "FN"],
        rows=table3_rows,
        col_widths_cm=[2.5, 2.5, 1.8, 1.8, 1.8, 1.6, 1.9, 2.3],
        bold_rows=tuple(bold_idx),
    )
    seq15_tt = df_seq[(df_seq["Seq"].astype(str) == "15") & (df_seq["Tracker"] == "tracktrack")].iloc[0]
    seq16_oc = df_seq[(df_seq["Seq"].astype(str) == "16") & (df_seq["Tracker"] == "ocsort")].iloc[0]
    seq19_sub = df_seq[df_seq["Seq"].astype(str) == "19"]
    add_p(
        doc,
        f"从表 3 可以观察到明显的场景差异：15 号与 16 号视频猪只分布相对清晰，TrackTrack 在 15 号视频上取得了 {float(seq15_tt['HOTA(%)']):.2f}% HOTA 与 {float(seq15_tt['IDF1(%)']):.2f}% IDF1（仅 {int(seq15_tt['IDSW'])} 次 IDSW），"
        f"OC-SORT 在 16 号视频上取得 {float(seq16_oc['HOTA(%)']):.2f}% HOTA 与 {float(seq16_oc['IDF1(%)']):.2f}% IDF1（实现 {int(seq16_oc['IDSW'])} 次身份切换）；"
        f"而 19 号视频猪只拥挤重叠且光照偏暗，导致所有跟踪器的 FN 均升至 {int(seq19_sub['FN'].min())}~{int(seq19_sub['FN'].max())}，整体 HOTA 降至 {float(seq19_sub['HOTA(%)'].min()):.2f}%~{float(seq19_sub['HOTA(%)'].max()):.2f}%，说明检测器的前端漏检是制约复杂猪舍跟踪上限的关键瓶颈。",
    )

    add_heading(doc, "4.4 跟踪可视化结果对比", level=2)
    add_p(
        doc,
        "图 5 展示了测试视频 15 第 150 帧上 5 种跟踪算法的同帧可视化对比（图中同步绘制边界框、行为类别、跟踪 ID 及最近 30 帧中心点运动轨迹）。"
        "可以看到，开启跨类别 NMS 去除重复框后，OC-SORT、TrackTrack 与 BoT-SORT 均能为每头猪维持唯一清晰框和稳定的 ID 编号与连续轨迹；ByteTrack 对大部分个体跟踪完整；"
        "而 DeepSORT 在猪只相互靠近区域仍更容易出现短轨迹和 ID 编号跳变。"
    )
    add_figure(doc, vis_grid_path, "图 5  测试视频 15 第 150 帧五种跟踪算法可视化对比（框+行为标签+ID+历史轨迹）", width_inches=6.2)

    # Section 5
    add_heading(doc, "5. 小组成员分工与贡献说明", level=1)
    add_p(
        doc,
        "按照课程要求（5 人小组，每人负责一种跟踪算法实验及结果分析），本组成员分工及各方法对应结果如表 4 所示："
    )
    def fmt_summary(r: pd.Series) -> str:
        return f"HOTA {float(r['HOTA(%)']):.2f}% / IDF1 {float(r['IDF1(%)']):.2f}% / MOTA {float(r['MOTA(%)']):.2f}% / IDSW {int(r['IDSW'])}"

    add_styled_table(
        doc,
        headers=["成员姓名", "学号", "负责算法与代码模块", "主要职责", "核心实验结果（测试集 15~19）"],
        rows=[
            ["黄检法", "202425220106", "TrackTrack\n(tracktrack_runner.py)", "接入官方仓库、调试 TPA/TAI 参数及结果汇报", fmt_summary(trk_tt)],
            ["张言富", "202425220629", "OC-SORT\n(ocsort_runner.py)", "OC-SORT 实验调参、统一指标评测与平台构建", fmt_summary(trk_oc)],
            ["赖铠斌", "202425220109", "BoT-SORT\n(botsort_runner.py)", "数据预处理、YOLO11s 检测训练与 BoT-SORT 实验", fmt_summary(trk_bot)],
            ["冯煜明", "202425220702", "ByteTrack\n(bytetrack_runner.py)", "ByteTrack 实验调参、检测缓存导出及 PPT 制作", fmt_summary(trk_byte)],
            ["杨济华", "202425220627", "DeepSORT\n(deepsort_runner.py)", "DeepSORT ReID 特征实验、视频可视化截图与报告汇总", fmt_summary(trk_deep)],
        ],
        col_widths_cm=[2.6, 2.2, 3.8, 3.8, 3.8],
    )

    # Section 6
    add_heading(doc, "6. 总结与展望", level=1)
    add_p(
        doc,
        "本实验依托 PIG22_subset 群养生猪数据集完成了从数据清洗转换、YOLO11s 行为检测训练到 5 种多目标跟踪算法公平评测的完整工程实现。"
        f"实验明确了开启跨类别 NMS 消除单猪重叠框后，以观测与轨迹运动为主导的 OC-SORT（HOTA={float(trk_oc['HOTA(%)']):.2f}%）、TrackTrack（HOTA={float(trk_tt['HOTA(%)']):.2f}%，IDSW={int(trk_tt['IDSW'])}）与 BoT-SORT（HOTA={float(trk_bot['HOTA(%)']):.2f}%，FP={int(trk_bot['FP'])}）"
        f"均显著优于传统依赖通用 ReID 外观特征的 DeepSORT（HOTA={float(trk_deep['HOTA(%)']):.2f}%，IDSW={int(trk_deep['IDSW'])}）。"
    )
    add_p(
        doc,
        "针对本次实验中暴露出的不足，后续可从以下三方面进一步改进："
        "（1）扩充 other 类及遮挡场景下的训练样本，或在 YOLO11s 主干中引入 EMA、SGE 等注意力机制与更高输入分辨率（如 1280），从源头上降低 19 号等复杂视频的漏检率；"
        "（2）针对生猪数据集专门训练猪只个体 ReID 模型，再结合 BoT-SORT 或 TrackTrack 以进一步压缩密集交错时的 IDSW；"
        "（3）在稳定跟踪 ID 的基础上，统计每头猪全天进食、躺卧和站立时长占比，构建养殖场个体异常行为自动预警系统。"
    )

    doc.save(str(OUT_DOCX))
    print(f"[DOCX] 已生成实验报告: {OUT_DOCX}")


def main() -> None:
    df_sum, df_seq = load_eval_tables()
    det_total = count_cached_detections()
    chart_path = ASSETS_DIR / "mot_benchmark_chart.png"
    vis_grid_path = ASSETS_DIR / "vis_comparison_grid.png"
    build_benchmark_chart(chart_path, df_sum)
    build_vis_collage(vis_grid_path, df_sum, df_seq, seq="15", frame_name="frame_0150.jpg")
    build_docx(chart_path, vis_grid_path, df_sum, df_seq, det_total)


if __name__ == "__main__":
    main()
