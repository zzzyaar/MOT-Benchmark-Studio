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

## 2. 小组超参数与结果记录表（各人填写）

| 算法 | 负责人 | 使用库/版本 | 检测器与置信度阈值 | 关键跟踪参数 | HOTA | IDF1 | MOTA | IDSW |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| ByteTrack | 待定 | - | - | - | - | - | - | - |
| TrackTrack | 待定 | - | - | - | - | - | - | - |
| OC-SORT | 待定 | - | - | - | - | - | - | - |
| BoT-SORT | 待定 | - | - | - | - | - | - | - |
| DeepSORT | 待定 | - | - | - | - | - | - | - |
