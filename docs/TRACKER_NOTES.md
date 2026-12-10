# 5 种跟踪算法实现备忘与实验记录模板

每位同学跑通自己负责的算法后，请把所用库版本、关键超参数和最终指标填回本文件，方便组长汇总进 Word 报告和答辩 PPT。

---

## 1. 实现建议参考

- **ByteTrack / BoT-SORT / OC-SORT**：建议优先使用 `boxmot`（接口统一：`tracker.update(dets_nx6, frame_bgr)` 直接吃 `[x1, y1, x2, y2, conf, cls]`），与本仓库 `BaseTracker` 接口几乎无缝对接。
- **DeepSORT**：可用 `boxmot.DeepOcSort`（或 `deep-sort-realtime` / 原版 DeepSORT 仓库）；注意需要加载 ReID 权重并传入 `frame_bgr`。
- **TrackTrack（CVPR 2025）**：参考官方仓库 `kamkyu94/TrackTrack`，重点关注两个模块配置：
  - `TPA`（Track-Perspective-Based Association）
  - `TAI`（Track-Aware Initialization）

---

## 2. 小组超参数与结果记录表（已实测更新）

统一检测器：`YOLO11s`（`best.pt`，Epoch 23 最优，验证集 `mAP@50=74.4%`, `mAP@50:95=57.2%`，测试推理 `conf=0.25, iou=0.50, agnostic_nms=True, imgsz=640`，共 `17452` 框，重叠同猪双框清零）。

| 算法 | 负责人 | 使用库/版本 | 关键跟踪参数 | HOTA(%) | IDF1(%) | MOTA(%) | IDSW | FP | FN |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OC-SORT** | **张言富** | `boxmot 26.0.0` | `det_thresh=0.25, iou_threshold=0.3, max_age=30` | **72.05** | **85.81** | **84.99** | 31 | 132 | **2764** |
| **TrackTrack** | 黄检法 | `kamkyu94/TrackTrack` | `det_thr=0.45, init_thr=0.50, tai_thr=0.55, match_thr=0.70` | 71.39 | 84.83 | 84.26 | **22** | 126 | 2921 |
| **BoT-SORT** | 赖铠斌 | `boxmot 26.0.0` | `det_thresh=0.25, use_cmc=True, use_embeddings=False` | 69.48 | 81.89 | 80.18 | 33 | **95** | 3737 |
| **ByteTrack** | 冯煜明 | `boxmot 26.0.0` | `min_conf=0.1, track_thresh=0.45, match_thresh=0.8` | 67.83 | 81.53 | 81.32 | 48 | 358 | 3237 |
| **DeepSORT** | 杨济华 | `deep-sort-realtime 1.3.2` | `embedder=mobilenet, max_cosine_distance=0.2, n_init=3` | 62.90 | 72.66 | 83.11 | 176 | 345 | 2773 |

### 启用 `agnostic_nms=True` 前后对照

- 关闭跨类别 NMS（旧）：共 `19650` 框（含 `2265` 对同猪不同类别重叠框，`413` 对涉及 `eat`）→ `TrackTrack 70.67%` / `BoT-SORT 68.23%` / `ByteTrack 64.81%` / `OC-SORT 57.56%` / `DeepSORT 54.42%`。
- 开启跨类别 NMS（新）：共 `17452` 框（同猪重叠对清零 `0`）→ 全部 5 种方法 HOTA/IDF1/MOTA/IDSW/FP **全面大幅提升**，其中 OC-SORT（`+14.49% HOTA`，`IDSW 433→31`）与 DeepSORT（`+8.48% HOTA`，`IDSW 501→176`）受益最显著。
