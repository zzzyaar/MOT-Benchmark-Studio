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

统一检测器：`YOLO11s`（`best.pt`，Epoch 23 最优，验证集 `mAP@50=74.4%`, `mAP@50:95=57.2%`，测试推理 `conf=0.25, iou=0.50, imgsz=640`）。

| 算法 | 负责人 | 使用库/版本 | 关键跟踪参数 | HOTA(%) | IDF1(%) | MOTA(%) | IDSW | FP | FN |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TrackTrack** | 待填 | `kamkyu94/TrackTrack` | `det_thr=0.45, init_thr=0.50, tai_thr=0.55, match_thr=0.70` | **70.67** | **83.24** | **82.97** | 54 | 378 | 2889 |
| **BoT-SORT** | 待填 | `boxmot 26.0.0` | `det_thresh=0.25, use_cmc=True, use_embeddings=False` | 68.23 | 80.00 | 78.82 | **39** | **352** | 3740 |
| **ByteTrack** | 待填 | `boxmot 26.0.0` | `min_conf=0.1, track_thresh=0.45, match_thresh=0.8` | 64.81 | 76.83 | 77.90 | 98 | 984 | 3228 |
| **OC-SORT** | 待填 | `boxmot 26.0.0` | `det_thresh=0.25, iou_threshold=0.3, max_age=30` | 57.56 | 63.17 | 75.07 | 433 | 1196 | 3233 |
| **DeepSORT** | 待填 | `deep-sort-realtime 1.3.2` | `embedder=mobilenet, max_cosine_distance=0.2, n_init=3` | 54.42 | 58.22 | 74.12 | 501 | 1852 | **2694** |
