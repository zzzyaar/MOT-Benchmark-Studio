# AI / 队友接手指南（HANDOFF）

> 本文档专门用于**向 GPT 等其他 AI 助手或新接手同学一次性交接上下文**，避免重复踩坑和重新摸索仓库结构。

---

## 1. 任务背景与硬性约束
- **课程任务**：《农业大数据分析》综合实验（5 人小组），基于 `PIG22_subset` 数据集完成 **生猪行为目标检测 + 5 种多目标跟踪算法对比**。
- **必须实现的 5 个跟踪算法**：`bytetrack`、`tracktrack`、`ocsort`、`botsort`、`deepsort`（5 人组无需 `Hybrid-SORT` / `FastTrack`）。
- **必须输出的指标**：`HOTA`、`IDF1`、`MOTA`、`IDSW`（外加检测阶段的 `mAP@0.5`、`mAP@0.5:0.95` 等）。
- **数据集类别（4 类）**：`0: eat`, `1: lie`, `2: other`, `3: stand`。
- **数据集分片**：`train/01~05`（5 个视频，已抽帧 1500 张 + YOLO 标签），`test/15~19`（5 个测试视频 + DarkLabel `*_gt.txt` 跟踪真值）。

---

## 2. 本机已知环境与已排查的坑
1. **硬件**：Windows 系统，NVIDIA GeForce RTX 3060 Laptop GPU（6 GB 显存），`batch=16`、`imgsz=640` 时如显存紧张请降至 `batch=8`。
2. **Python 通用 GPU 环境（已配好）**：
   - 本机长期通用环境路径：`F:\envs\torch312-cu121\Scripts\python.exe`（底层独立 Python 3.12.14 在 `F:\envs\python312\`）。
   - 已安装并验证：`torch 2.5.1+cu121 (CUDA=True)`、`torchvision 0.20.1+cu121`、`ultralytics 8.4.231`、`boxmot 26.0.0`、`motmetrics 1.4.0`、`opencv-python 4.11.0`。
   - 系统默认 PATH 中的 `python` 仍是 `3.7.0`，运行项目脚本时请务必使用 `F:\envs\torch312-cu121\Scripts\python.exe`（或先 `Activate.ps1`）。
3. **数据集路径坑（已解决）**：
   - `PIG22_subset.rar\PIG22_subset.rar` 是唯一有效的完整数据集压缩包。
   - `新建文件夹\PIG22_subset.part1~3.rar` 全为 `0x00` 空字节无效文件，不可使用。
   - 原压缩包内 `images/train/01/img/` 比 `labels/train/01/` 多一层 `img/`，`scripts/prepare_data.py` 已内置路径整理逻辑来修复。
4. **DarkLabel 真值格式（已验证）**：
   - `xx_gt.txt` 每行格式：`frame_idx(0-based),num_objs,track_id(0-based),x1,y1,x2,y2,label,...`。
   - `src/pigmot/data/darklabel.py` 已实装解析与 MOTChallenge（1-based）转换。

---

## 3. 代码架构契约（接手时不要破坏）
- **统一接口**：`src/pigmot/trackers/base.py` 中的 `BaseTracker`、`Detection`、`TrackBox`。
- **各算法独立模块**：`src/pigmot/trackers/<name>_runner.py`，通过 `src/pigmot/trackers/__init__.py` 注册。
- **数据流文件契约**：
  - MOT 真值：`data/mot_gt/test/<seq>/gt/gt.txt`
  - 缓存检测框：`outputs/detections/<seq>.txt`（`frame_1based,x1,y1,x2,y2,conf,class_id`）
  - 跟踪预测输出：`outputs/tracks/<tracker>/<seq>.txt`（标准 MOTChallenge 行格式：`frame,id,x,y,w,h,conf,cls+1,-1,-1`）

---

## 4. 当前开发进度清单

| 模块/文件 | 当前状态 | 下一步要做的事 |
| :--- | :--- | :--- |
| `src/pigmot/data/darklabel.py` | **已实现** | 解压后直接测试运行 |
| `scripts/prepare_data.py` | **已实现** | 解压数据集到 `data/PIG22_subset` 后执行验证 |
| `scripts/train_detector.py` | **基础可运行骨架** | 使用 `F:\envs\torch312-cu121\Scripts\python.exe` 启动 YOLO 训练 |
| `scripts/export_detections.py` | **骨架 (TODO)** | 实现逐帧推理并导出 `outputs/detections/<seq>.txt` |
| `scripts/run_track.py` | **骨架 (TODO)** | 补全视频读取、帧循环调用 `tracker.update()` 与写文件 |
| `src/pigmot/trackers/*_runner.py` | **骨架 (TODO)** | 5 个算法分别接入 `boxmot` / `deep-sort-realtime` / `TrackTrack` |
| `scripts/evaluate.py` | **骨架 (TODO)** | 接入 `motmetrics`（MOTA/IDF1/IDSW）与 `TrackEval`（HOTA） |
| `scripts/visualize.py` | **骨架 (TODO)** | 补全 OpenCV 绘制框、标签、ID、轨迹线与截图保存 |

---

## 5. 给 GPT 接手时的推荐提问模板

当你把仓库或某个报错交给 GPT 处理时，可直接复制下面这段开场白：

```text
请先阅读本仓库的 README.md、docs/HANDOFF.md 和 docs/PIPELINE.md。
项目环境是 Windows + F:\envs\torch312-cu121\Scripts\python.exe (Python 3.12.14, torch 2.5.1+cu121) + RTX 3060 6GB，数据集是 PIG22_subset（4类生猪行为 eat/lie/other/stand，测试集 15~19）。
不要改动 src/pigmot/trackers/base.py 的接口契约。
我现在要实现/解决的具体问题是：
[在这里写你的任务，例如：补全 scripts/evaluate.py，用 motmetrics 和 TrackEval 计算 HOTA/IDF1/MOTA/IDSW 并输出 Markdown 表格]
报错信息或相关代码文件如下：
[...]
```
