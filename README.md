# MOT-Benchmark-Studio（多目标跟踪算法对比实验平台）

《农业大数据分析》第 16 周综合实验代码仓库、全套评测结果与离线可视化对比平台（当前内置并评测 `PIG22_subset` 群养生猪行为检测与跟踪基准数据集，跟踪框架本身类别无关、可扩展至其他视频与目标）。

> 课程详细要求与老师原话汇总见 [综合实验说明与文件清单.md](综合实验说明与文件清单.md)，5 种跟踪器调参记录见 [docs/TRACKER_NOTES.md](docs/TRACKER_NOTES.md)。

---

## 1. 小组分工与实测结果总览（5人每人1种跟踪算法）

在共享检测器 `YOLO11s`（`weights/best.pt`，验证集 `mAP@50 = 74.4%`、`mAP@50:95 = 57.2%`；测试推理开启 `agnostic_nms=True` 消除单目标多类别重叠框，共 `17,452` 框）输入下，测试集 `15~19`（共 `1,500` 帧、`19,500` 个 GT 框）对比结果如下：

| 算法名称 | 代码模块 | 负责人 | HOTA(%) | IDF1(%) | MOTA(%) | IDSW | FP | FN | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **OC-SORT** | `src/pigmot/trackers/ocsort_runner.py` | **张言富** | **72.05** | **85.81** | **84.99** | 31 | 132 | **2764** | 已完成 |
| **TrackTrack** | `src/pigmot/trackers/tracktrack_runner.py` | 黄检法 | 71.39 | 84.83 | 84.26 | **22** | 126 | 2921 | 已完成 |
| **BoT-SORT** | `src/pigmot/trackers/botsort_runner.py` | 赖铠斌 | 69.48 | 81.89 | 80.18 | 33 | **95** | 3737 | 已完成 |
| **ByteTrack** | `src/pigmot/trackers/bytetrack_runner.py` | 冯煜明 | 67.83 | 81.53 | 81.32 | 48 | 358 | 3237 | 已完成 |
| **DeepSORT** | `src/pigmot/trackers/deepsort_runner.py` | 杨济华 | 62.90 | 72.66 | 83.11 | 176 | 345 | 2773 | 已完成 |

> 组员名单（5 人）：黄检法 `202425220106`（TrackTrack）、张言富 `202425220629`（OC-SORT）、赖铠斌 `202425220109`（BoT-SORT）、冯煜明 `202425220702`（ByteTrack）、杨济华 `202425220627`（DeepSORT）。

---

## 2. 目录结构

```text
├── configs/
│   └── experiment.yaml          # 数据集、训练参数、跟踪器、评测指标统一配置
├── data/
│   ├── PIG22_subset/videos/test/# 测试集 15~19 原视频与标注（仓库已内置，可直接评测与演示）
│   ├── mot_gt/                  # 标准 MOTChallenge 真值 gt.txt（15~19）
│   └── pig22_yolo.yaml          # YOLO 数据集配置
├── docs/
│   ├── PIPELINE.md              # 数据准备 → 检测训练 → 跟踪 → 评测 → 可视化完整流程
│   ├── HANDOFF.md               # 架构契约与交接指南
│   └── TRACKER_NOTES.md         # 5 种跟踪算法超参数与对比记录
├── outputs/
│   ├── detections/              # 共享 YOLO11s (agnostic_nms=True) 测试集缓存检测框
│   ├── tracks/                  # 5 种跟踪器的完整 MOT 预测轨迹文件
│   ├── metrics/                 # summary.csv / per_sequence.csv / summary.md
│   ├── report_assets/           # 报告对比柱状图与 5 算法可视化网格拼接图
│   └── vis/                     # 测试视频 15 的 5 算法对比视频及关键帧截图
├── runs/detect/pig22_yolo/      # YOLO11s 训练曲线、混淆矩阵与结果 CSV
├── scripts/
│   ├── demo_app.py              # 离线多算法对比 Web 展示平台（推荐直接启动演示）
│   ├── prepare_data.py          # 数据集解析与 MOT 真值转换
│   ├── train_detector.py        # YOLO11s 检测模型训练
│   ├── export_detections.py     # 导出共享检测框（支持 agnostic_nms）
│   ├── run_track.py             # 统一跟踪入口：--tracker <name>
│   ├── evaluate.py              # 统一计算 HOTA / IDF1 / MOTA / IDSW / FP / FN
│   ├── visualize.py             # 导出跟踪视频与关键帧截图
│   └── generate_report.py       # 自动汇总图表并生成 Word 实验报告
├── src/pigmot/
│   ├── demo/                    # Web 展示平台后端推理引擎与静态前端页面
│   ├── data/darklabel.py        # DarkLabel *_gt.txt 解析与 MOT 转换
│   └── trackers/                # 5 种 MOT 跟踪器统一封装（BaseTracker 接口）
├── third_party/TrackTrack/      # CVPR 2025 TrackTrack 官方源码
├── weights/                     # 已训练好的 best.pt 与预训练 yolo11s.pt
├── 综合实验报告_群养生猪行为识别与多目标跟踪对比实验.docx
├── CONTRIBUTING.md              # 5 人 Git 协作规范
├── requirements.txt             # Python 依赖清单
└── README.md
```

---

## 3. 快速开始（Quickstart）

### 第一步：准备 Python 环境
- 本机长期通用 GPU 环境：`F:\envs\torch312-cu121`（Python `3.12.14` + `torch 2.5.1+cu121` CUDA + `ultralytics` + `boxmot 26.0.0` + `motmetrics 1.4.0`）。
- 队友拉取仓库后安装依赖（建议先按本机 CUDA 安装 PyTorch，再装其余依赖）：
```powershell
pip install -r requirements.txt
```

### 第二步：启动 Web 对比展示平台（拉取即用，无需重训）
仓库已直接包含 `weights/best.pt`、测试视频 `15~19`、`outputs/metrics/` 与 `third_party/TrackTrack/`：
```powershell
python scripts/demo_app.py --port 8765
```
启动后浏览器访问 `http://127.0.0.1:8765/`：
- **默认离线对比模式（先推理后播放）**：选内置测试视频或上传本地视频，同时勾选多种跟踪算法，共享一次 YOLO11s 检测推理后，可在同一时间轴无缝切换不同算法视频、开启双算法分屏对比，并查看无真值条件下的客观耗时/FPS/轨迹连续性对比表。
- **实时推理模式**：可选开启单算法实时逐帧流或本地摄像头。
- **实验基准数据总览**：查看测试集 `15~19` 的完整定量指标与分序列对比图表。

### 第三步：命令行复现完整跟踪、评测与报告生成
```powershell
# 1. 重导共享检测框（已内置，按需重跑）
python scripts/export_detections.py --weights weights/best.pt

# 2. 运行任意单算法或全部跟踪器
python scripts/run_track.py --tracker ocsort
python scripts/evaluate.py --all
python scripts/visualize.py --tracker ocsort --seq 15

# 3. 补全组员名单后一键重新生成 Word 实验报告
python scripts/generate_report.py
```

---

## 4. 最终交付物核对清单
- [x] **综合实验代码与 Web 展示平台**：5 种 MOT 算法全部跑通、`agnostic_nms=True` 消融提点完成、交互式 Web 展示平台可用并已推送 GitHub。
- [x] **综合实验报告 Word**：`综合实验报告_群养生猪行为识别与多目标跟踪对比实验.docx` 已基于最新完整评测结果自动生成（包含实验原理、图表、关键帧对比、分工表与总结；**5 位组员姓名与学号已全部填入，可定稿提交**）。
- [x] **答辩 PPT**：`综合实验答辩PPT/综合实验答辩PPT.pptx`（15 页，3~5 分钟汇报，含 5 种算法路线对比与精度拆解，分工表已填入 5 位组员姓名与学号）
