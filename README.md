# PIG22 群养生猪行为检测与多目标跟踪对比实验

《农业大数据分析》第 16 周综合实验代码框架（5 人小组协作版）。

> 课程详细要求与老师原话汇总见 [综合实验说明与文件清单.md](综合实验说明与文件清单.md)。

---

## 1. 小组分工（5人每人1种跟踪算法）

| 算法名称 | 代码模块（个人负责文件） | 分支名建议 | 负责人 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **ByteTrack** | `src/pigmot/trackers/bytetrack_runner.py` | `feat/bytetrack` | 待定 | 骨架待实现 |
| **TrackTrack** | `src/pigmot/trackers/tracktrack_runner.py` | `feat/tracktrack` | 待定 | 骨架待实现 |
| **OC-SORT** | `src/pigmot/trackers/ocsort_runner.py` | `feat/ocsort` | 待定 | 骨架待实现 |
| **BoT-SORT** | `src/pigmot/trackers/botsort_runner.py` | `feat/botsort` | 待定 | 骨架待实现 |
| **DeepSORT** | `src/pigmot/trackers/deepsort_runner.py` | `feat/deepsort` | 待定 | 骨架待实现 |

> 公共模块（检测器训练、数据转换、统一评测与可视化）由组长或指定同学先在 `main` 跑通，随后全组共用同一份检测结果分别跑各自负责的跟踪器，确保变量唯一、对比公平。

---

## 2. 目录结构

```text
├── configs/
│   └── experiment.yaml          # 数据集、训练参数、跟踪器、评测指标统一配置
├── docs/
│   ├── PIPELINE.md              # 数据准备 → 检测训练 → 跟踪 → 评测 → 可视化完整流程
│   ├── HANDOFF.md               # AI / 队友接手指南（架构契约、已踩坑点、GPT 交接模板）
│   └── TRACKER_NOTES.md         # 5 种跟踪算法实现备忘与参数记录模板
├── scripts/
│   ├── prepare_data.py          # 生成 MOT 格式真值 gt.txt + 整理 YOLO 训练目录（已实现）
│   ├── train_detector.py        # 训练全组共用的 YOLO 检测模型
│   ├── export_detections.py     # 导出测试集 15~19 的缓存检测框（保证 5 人输入一致）
│   ├── run_track.py             # 统一跟踪入口：--tracker <name>
│   ├── evaluate.py              # 统一计算 HOTA / IDF1 / MOTA / IDSW / FP / FN
│   └── visualize.py             # 绘制检测框、行为类别、ID、轨迹并导出关键帧截图
├── src/pigmot/
│   ├── data/darklabel.py        # PIG22 DarkLabel *_gt.txt 解析与 MOT 转换（已实现）
│   └── trackers/
│       ├── base.py              # BaseTracker / Detection / TrackBox 统一接口
│       ├── __init__.py          # 跟踪器注册表
│       └── *_runner.py          # 5 位组员各自独立实现的文件
├── outputs/                     # 跟踪输出、评测表格、可视化截图（已被 .gitignore 忽略）
├── CONTRIBUTING.md              # 5 人 Git 协作规范
├── requirements.txt             # Python 依赖清单
└── README.md
```

---

## 3. 快速开始（Quickstart）

### 第一步：使用本机长期 GPU Python 环境（已配置好）
> 本机已配置好独立通用环境 **`F:\envs\torch312-cu121`**（Python `3.12.14` + `torch 2.5.1+cu121` CUDA + `torchvision 0.20.1+cu121` + `ultralytics 8.4.231` + `boxmot 26.0.0` + `motmetrics 1.4.0`），以后其他作业或毕设也可直接复用。

```powershell
# 激活通用 GPU 环境（或直接用 F:\envs\torch312-cu121\Scripts\python.exe）
F:\envs\torch312-cu121\Scripts\Activate.ps1
```

如果是在其他组员电脑上新配环境，建议创建 Python 3.10～3.12 虚拟环境并按 CUDA 安装 PyTorch 后执行：
```powershell
pip install -r requirements.txt
```

### 第二步：数据集与 TrackTrack 源码（本机已就绪）
1. 本机已将 `PIG22_subset.rar\PIG22_subset.rar` 解压至 `data\PIG22_subset\` 并跑通 `prepare_data.py`（已生成 `data\pig22_yolo.yaml` 与 `data\mot_gt\test\15~19\gt\gt.txt`）。
2. 如在其他电脑复现，解压后执行预处理脚本，并克隆 `TrackTrack` 官方源码到 `third_party/TrackTrack`：
```powershell
F:\envs\torch312-cu121\Scripts\python.exe scripts/prepare_data.py --dataset-root data/PIG22_subset
git clone --depth 1 https://github.com/kamkyu94/TrackTrack.git third_party/TrackTrack
```

### 第三步：跑通全组共用的检测器（1人执行后群内共享 `best.pt` 和 `outputs/detections/`）
```powershell
python scripts/train_detector.py --data data/pig22_yolo.yaml --model yolo11s.pt --epochs 100 --batch 16
python scripts/export_detections.py --weights weights/best.pt
```

### 第四步：各自运行负责的跟踪器、评测指标并导出截图
```powershell
python scripts/run_track.py --tracker bytetrack
python scripts/evaluate.py --tracker bytetrack
python scripts/visualize.py --tracker bytetrack --seq 15
```

全组汇总评测对比表：
```powershell
python scripts/evaluate.py --all
```

---

## 4. 最终交付物核对清单
- [ ] **答辩 PPT**（3～5 分钟，组长或派 1 名组员汇报）
- [ ] **综合实验报告 Word**：注明每位同学负责的方法与结果，附 **HOTA / IDF1 / MOTA / IDSW** 指标表、程序运行截图、跟踪可视化对比图
