# 仓库可复现性与卫生修复设计（2026-12-20）

## 背景与证据

在 `topprismdata/neptune-spear-kg`（main `14cd27d`）上核对出五处缺陷：

| # | 缺陷 | 实测证据 |
|---|---|---|
| 1 | `.crunchdao/token` 被 git 追踪（两处，128 字节） | `git ls-files \| grep crunchdao/token` → 2 |
| 2 | `data/` 缺失导致图谱不可重编译、测试失败 | `python scripts/build_viewer.py` → `FileNotFoundError: data/meta.json` |
| 3 | 24 处 `/Users/ghb/neptune-spear-kg` 硬编码路径 | `grep -rn` → 24 |
| 4 | ONSO 版本号四处打架（README v2.0 / schema 4.1.0 / viewer v3.0+v4.0） | `grep` → 14 处旧版本串 |
| 5 | `benchmarks/datacrunch2/evolution_tree.json` 台账停在 v1.0（HWM 0.08167，无 v2.1 节点） | `best_node_id=v1.0`，`nodes=11` |
| 6 | ForecastBench 测试依赖 gitignore 的 `raw/questions_2026-12-06.json`，克隆后不可离线运行 | `ModuleNotFoundError` / `FileNotFoundError` |

基线测试（干净分支 `fix/repro-hygiene`，`14cd27d`）：

```
tests/test_onso_v4.py                exit 1  FAILED (errors=1)
tests/test_datacrunch2_main.py       exit 1  FAILED (errors=1)
tests/test_forecastbench_submitter.py exit 1 ModuleNotFoundError
benchmarks/crunchdao_sb/test_sbo_v50.py exit 1 FAILED (failures=1, errors=7)
```

## 方案（按顺序，单分支 `fix/repro-hygiene`）

1. **凭据清理**：`git rm --cached` 两个 token；`.gitignore` 追加 `.crunchdao/` 与 `**/.crunchdao/token`。token 轮换需账号侧操作，不在本仓库内完成，报告中标注为外部后续动作。
2. **数据重建**：从 `viewer/graph.html` 内嵌的 `KG_DATA` 反向拆出 `data/meta.json` + `data/phase1..6.json`（按 phase 过滤 nodes/edges）。已在临时副本验证：重建后 `scripts/build_viewer.py` 输出与原 `viewer/graph.html` 的 `KG_DATA`/`ALGO`/`SCHEMA` JSON 完全相等（`==` True，字节长度 168902 相同）。`.gitignore` 对 `data/` 增加 7 条白名单否定，使这 7 个文件可追踪；其他 `data/` 内容仍被忽略。
3. **相对路径**：所有脚本的仓库根改为基于 `__file__` 计算（`Path(__file__).resolve().parents[...]` 或 `os.path.dirname(os.path.abspath(__file__))`），保留原数据/输出路径拼接逻辑；`scripts/morning_settle_1221.sh` 用 `$(cd "$(dirname "$0")/.." && pwd)`。
4. **版本统一到 ONSO v4.1.0**（`ontology/onso_schema.json` 的 4.1.0 是本体唯一权威版本）：更新 `README.md`、`scripts/build_viewer.py` 模板与打印、`data/meta.json`、六卷案卷页脚、`reports/epistemology_and_philosophy.md`、`scripts/algo_engine.py` 首行 docstring；然后重跑 `build_viewer.py` 重新生成 `viewer/graph.html`。
5. **台账更新**：`benchmarks/datacrunch2/evolution_tree.json` 增加 `v2.1` 节点（PROMOTED，local_cv 0.06160），`best_node_id=v2.1`，`high_water_mark_cv=0.06160`，保留 `high_water_mark_cloud=0.038709`（v0.1_base），加 `protocol_note` 说明 v1.0 0.08167 为 9-moon 乐观值、v2.0 云端 0.027564。同步修正 `main.py` 顶部 docstring 中 55%/30%/15% → 50%/25%/25%（代码常量已是后者）。
6. **测试可运行**：
   - `tests/test_forecastbench_submitter.py` 指向 `benchmarks/forecastbench/raw/questions_2026-12-06.json`；将该文件（1.5MB，官方公开题集）纳入追踪（`.gitignore` 对 `raw/` 加白名单 `!benchmarks/forecastbench/raw/questions_2026-12-06.json`），保持测试离线可跑。
   - 新增 `tests/test_repo_hygiene.py` 作为结构性防线（pstack: encode lessons in structure）：断言无被追踪的 token、无硬编码 `/Users/ghb/neptune-spear-kg`、版本号一致、data 可编译、台账含 v2.1。
   - 新增 `FEATURE_MAP.md`（pstack 路由索引，<50 行）。
7. **验证**：四个测试文件全绿；`build_viewer.py` 成功；`pytest tests/ -q` 通过；git diff 核对无意外改动。

## 非目标

- 不轮换 CrunchDAO token（需账号侧操作）。
- 不补 DataCrunch 的 685MB parquet（体积大、受竞赛条款约束；测试用合成切片）。
- 不改任何模型逻辑、超参或已提交的预测产物。
- 不修复 `HANDOFF.md` 中 macOS 本机路径与 iCloud 约束（那是协调者机器的运行手册，非可移植代码）。
- 不重写历史提交（token 仍在历史里；清理当前树 + 轮换是标准处置，重写历史需用户明确授权）。

## 验收

| 检查 | 通过标准 |
|---|---|
| `python tests/test_onso_v4.py` | 7/7 OK |
| `python tests/test_datacrunch2_main.py` | 4/4 OK |
| `python tests/test_forecastbench_submitter.py` | 3/3 OK |
| `python benchmarks/crunchdao_sb/test_sbo_v50.py` | 8/8 OK |
| `python scripts/build_viewer.py` | exit 0，150 nodes / 205 edges |
| `git ls-files \| grep crunchdao/token` | 空 |
| `grep -rn /Users/ghb/neptune-spear-kg --include=*.py --include=*.sh` | 空 |
