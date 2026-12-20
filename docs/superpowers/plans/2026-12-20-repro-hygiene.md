# 仓库可复现性与卫生修复 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法跟踪进度。

**目标：** 让 `topprismdata/neptune-spear-kg` 在任意克隆路径下可编译、可测试，清除入库凭据，统一版本号与台账。

**架构：** 从 `viewer/graph.html` 内嵌数据重建 `data/`（7 个 JSON），所有脚本改为基于 `__file__` 的仓库相对路径，版本统一到 `ontology/onso_schema.json` 的 4.1.0，新增结构性卫生测试与 `FEATURE_MAP.md`。

**技术栈：** Python 3.13（项目原 3.10.14，语法兼容）、unittest、git、GitHub CLI。

**规格：** `docs/superpowers/specs/2026-12-20-repro-hygiene-design.md`

---

### 任务 1：凭据清理 + 结构性卫生测试（红灯先行）

**文件：**
- 修改：`.gitignore`
- 删除（索引）：`benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/.crunchdao/token`、`benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/.crunchdao/token`
- 创建：`tests/test_repo_hygiene.py`

- [ ] **步骤 1：写失败的卫生测试** `tests/test_repo_hygiene.py`：断言无被追踪 token、无 `/Users/ghb/neptune-spear-kg` 硬编码、版本串统一、`data/` 可被 `build_viewer` 读取、datacrunch 台账含 v2.1。
- [ ] **步骤 2：运行测试确认失败**（当前分支 4 类断言全红）。
- [ ] **步骤 3：`git rm --cached` 两个 token；`.gitignore` 加 `.crunchdao/` 与 `**/.crunchdao/token`。**
- [ ] **步骤 4：运行测试**，token 断言转绿，其余仍红。
- [ ] **步骤 5：Commit** `fix: untrack .crunchdao tokens and add repo hygiene test`

### 任务 2：从 viewer 重建 `data/` 并白名单追踪

**文件：**
- 创建：`data/meta.json`、`data/phase1.json` … `data/phase6.json`
- 修改：`.gitignore`（`data/` 下 7 条 `!` 白名单）

- [ ] **步骤 1：运行脚本** 从 `viewer/graph.html` 的 `KG_DATA` 按 phase 拆分写出 7 个文件；断言 150 nodes / 205 edges。
- [ ] **步骤 2：运行 `python scripts/build_viewer.py`**，输出 150 nodes / 205 edges；比对重建后 `KG_DATA`/`ALGO`/`SCHEMA` 与原文件 JSON 相等。
- [ ] **步骤 3：`git add -f data/*.json` 并 Commit** `fix: reconstruct ONSO data/ from viewer so graph rebuilds`

### 任务 3：路径相对化（24 处）

**文件：** `benchmarks/crunchdao_sb/*.py`（11）、`benchmarks/datacrunch2/exp_v*.py`（8）、`tests/test_datacrunch2_main.py`、`tests/test_forecastbench_submitter.py`、`scripts/morning_settle_1221.sh`

- [ ] **步骤 1：逐个替换**为 `Path(__file__).resolve().parents[...]` / `os.path.dirname(os.path.abspath(__file__))`；缺 `Path` 导入的脚本用 `os.path`。
- [ ] **步骤 2：`py_compile` 全部 .py**；`python benchmarks/crunchdao_sb/test_sbo_v50.py` 8/8 OK；`python tests/test_datacrunch2_main.py` 4/4 OK。
- [ ] **步骤 3：Commit** `fix: replace hardcoded /Users/ghb paths with repo-relative paths`

### 任务 4：版本统一到 ONSO v4.1.0 并重建 viewer

**文件：** `README.md`、`scripts/build_viewer.py`、`scripts/algo_engine.py`、`reports/phase*_dossier.md`（6）、`reports/epistemology_and_philosophy.md`、`data/meta.json`、`viewer/graph.html`（重建）

- [ ] **步骤 1：替换 14 处旧版本串**为 4.1 / 4.1.0。
- [ ] **步骤 2：重跑 `python scripts/build_viewer.py`**；`grep` 确认无 v2.0/v3.0/v4.0 残留（`KG_DATA.meta.project` 同步）。
- [ ] **步骤 3：Commit** `docs: unify ONSO version to v4.1.0 across README/viewer/reports`

### 任务 5：台账更新

**文件：** `benchmarks/datacrunch2/evolution_tree.json`、`benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/main.py`（docstring）

- [ ] **步骤 1：追加 v2.1 节点**（PROMOTED，local_cv 0.06160，cloud_lb null），`best_node_id=v2.1`，`high_water_mark_cv=0.06160`，`high_water_mark_cloud=0.038709`，`protocol_note` 说明 0.08167 为 9-moon 乐观值。
- [ ] **步骤 2：`main.py` docstring** 55%/30%/15% → 50%/25%/25%。
- [ ] **步骤 3：Commit** `docs: sync datacrunch2 evolution_tree ledger to v2.1`

### 任务 6：ForecastBench 测试离线化 + FEATURE_MAP

**文件：** `benchmarks/forecastbench/raw/questions_2026-12-06.json`（新增，官方公开题集）、`.gitignore`、`FEATURE_MAP.md`

- [ ] **步骤 1：写入官方题集文件**（1.5MB）；`.gitignore` 白名单 `!benchmarks/forecastbench/raw/questions_2026-12-06.json`。
- [ ] **步骤 2：`python tests/test_forecastbench_submitter.py`** 3/3 OK。
- [ ] **步骤 3：写 `FEATURE_MAP.md`**（<50 行：入口、数据契约、验收命令）。
- [ ] **步骤 4：Commit** `test: make forecastbench validator test offline-runnable; add FEATURE_MAP`

### 任务 7：全量验证

- [ ] **步骤 1：** 四个测试文件逐个跑全绿；`pytest tests/ -q`；`build_viewer.py`。
- [ ] **步骤 2：** 卫生测试全绿；`git status` 干净。
