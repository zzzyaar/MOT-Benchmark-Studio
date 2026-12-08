# 5 人团队 Git 协作规范

为避免多人同时改代码发生冲突，也避免把几个 GB 的数据集和模型权重推到 Git 仓库里，请全组遵守以下规则：

## 1. 严禁提交的文件（已配置在 `.gitignore`）
- 数据集压缩包与解压目录（`PIG22_subset.rar/`、`data/`、`*.rar`、`*.mp4`、`*.jpg`）
- 训练权重与输出缓存（`weights/`、`runs/`、`outputs/`、`*.pt`、`*.pth`）
- 参考 PDF / PPT / Word（`*.pdf`、`*.pptx`、`*.docx`，组内用群文件共享即可）

> 每个人只需要把各自负责的**代码修改**、**参数配置**和（如需汇总）**最终指标 Markdown/CSV 表格**提交到仓库。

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
