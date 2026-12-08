# 实验端到端流程说明（PIPELINE）

## 阶段 1：数据集验证与格式转换
`PIG22_subset` 原始目录有两处需要注意的细节：
1. **训练集图片与标签路径不对称**：
   - 图片位于 `images/train/01~05/img/01_000000.jpg`（多了一层 `img/`）；
   - 标签位于 `labels/train/01~05/01_000000.txt`（没有 `img/`）。
   - `scripts/prepare_data.py` 会通过硬链接/复制在 `data/yolo/` 下整理出标准 YOLO 目录并生成 `data/pig22_yolo.yaml`（前 4 段 `01~04` 作 `train` 共 1200 张，第 `05` 段作 `val` 共 300 张，可在命令行通过 `--train-seqs` / `--val-seqs` 调整）。
2. **测试集真值格式（DarkLabel → MOTChallenge）**：
   - `videos/test/15~19/xx_gt.txt` 每行格式为：
     `frame_idx,num_objs,id,x1,y1,x2,y2,cls,...`（0-based 帧号和 ID）。
   - `scripts/prepare_data.py` 调用 `src/pigmot/data/darklabel.py` 将其转为 1-based 的标准 MOTChallenge 格式 `data/mot_gt/test/<seq>/gt/gt.txt`：
     `frame,id,bb_left,bb_top,bb_width,bb_height,conf,class_id,visibility`。

---

## 阶段 2：共享检测器训练与检测缓存
- 使用 `scripts/train_detector.py` 在 `data/pig22_yolo.yaml` 上训练 1 个检测模型（4 类：`0: eat`, `1: lie`, `2: other`, `3: stand`）。
- 建议用 `scripts/export_detections.py` 把测试视频 `15~19` 的检测结果缓存到 `outputs/detections/<seq>.txt`（格式 `frame_1based,x1,y1,x2,y2,conf,class_id`），通过群文件或网盘发给 5 名组员。
  - **好处**：5 个跟踪算法吃进去的检测框完全一致，真正做到**公平消融对比**，且不用每台电脑都重训一遍 YOLO。

---

## 阶段 3：各自实现并运行跟踪器
每位组员只需实现自己对应文件中的两个方法：
- `reset(self) -> None`：在每段新测试视频开始前重置跟踪器状态（防止跨视频 ID 串号）。
- `update(self, detections: List[Detection], frame_bgr) -> List[TrackBox]`：输入当前帧检测框与 BGR 图像，返回跟踪后的 `TrackBox` 列表。

`scripts/run_track.py --tracker <name>` 会统一把结果写到：
- `outputs/tracks/<name>/15.txt` ~ `19.txt`（标准 MOTChallenge 预测格式）。

---

## 阶段 4：统一评测指标与可视化
- `scripts/evaluate.py --all` 读取 `data/mot_gt/test/<seq>/gt/gt.txt` 与 `outputs/tracks/<name>/<seq>.txt`，计算并汇总：
  - **HOTA**（High-Order Tracking Accuracy）
  - **IDF1**（ID 保持 F1 分数）
  - **MOTA**（多目标跟踪准确度）
  - **IDSW**（ID 切换次数，越低越好）
  - **FP / FN**（误检 / 漏检数）
- `scripts/visualize.py --tracker <name> --seq 15` 叠加检测框、行为类别、跟踪 ID 与历史轨迹，导出渲染视频及关键帧截图，直接贴入 Word 报告和答辩 PPT。
