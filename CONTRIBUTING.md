# 5 人团队 Git 协作规范

为避免多人同时改代码发生冲突，也避免把几个 GB 的数据集和模型权重推到 Git 仓库里，请全组遵守以下规则：

## 1. 不纳入 Git 追踪的超大临时文件（已配置在 `.gitignore`）
- 原始数据集压缩包与分卷（`PIG22_subset.rar/`、`新建文件夹/`、`*.rar`、`*.zip` —— 超过 GitHub 单文件 `100 MB` 上限）
- 训练集视频与抽帧图片缓存（`data/yolo/`、`data/PIG22_subset/images/`、`data/PIG22_subset/labels/`、`data/PIG22_subset/videos/train/`）
- 训练冗余中间权重与 Web 演示运行时缓存（`runs/detect/pig22_yolo/weights/`、`outputs/demo_runs/`、`outputs/demo_uploads/`）

> 已完成训练的 `weights/best.pt`、测试集 `15~19` 视频与真值、`outputs/` 评测图表与对比视频、`third_party/TrackTrack/` 及 Word 报告均**已纳入本仓库**，队友 `git clone` 后可直接运行演示平台与评估脚本。日常开发仍只提交各自代码与配置修改即可。

---

## 2. 分支与文件所有权规则

1. **`main` 分支**：保持可运行状态，存放公共数据预处理、检测器脚本、统一评测脚本及接口定义。
2. **个人开发分支**（从最新 `main` 拉取）：
   - `feat/bytetrack` → 只修改 `src/pigmot/trackers/bytetrack_runner.py`
   - `feat/tracktrack` → 只修改 `src/pigmot/trackers/tracktrack_runner.py`
   - `feat/ocsort` → 只修改 `src/pigmot/trackers/ocsort_runner.py`
   - `feat/botsort` → 只修改 `src/pigmot/trackers/botsort_runner.py`
   - `feat/deepsort` → 只修改 `src/pigmot/trackers/deepsort_runner.py`
3. **不要直接改动 `src/pigmot/trackers/base.py` 或 `scripts/evaluate.py` 的输入输出格式**；如果确实需要改公共接口，先在群里同步后在 `main` 统一改，其他人再 `git pull --rebase origin main`。

---

## 3. 日常提交流程

```powershell
# 1. 开始开发前先同步最新 main
git checkout main
git pull origin main

# 2. 切到自己负责的分支（以 ocsort 为例）
git checkout -b feat/ocsort   # 首次创建加 -b，之后直接 git checkout feat/ocsort

# 3. 编写代码并本地测试通过后提交
git status
git add src/pigmot/trackers/ocsort_runner.py docs/TRACKER_NOTES.md
git commit -m "feat(ocsort): implement OC-SORT tracker runner and record metrics"

# 4. 推送并合并到 main
git push -u origin feat/ocsort
```
