# ONSO v4.1 — 2011 抓捕本·拉登完整复原专业本体与知识图谱工程

本项目基于 **ONSO v4.1（Operation Neptune Spear Intelligence Ontology）** 构建，融合五大情报学与网络科学权威框架：
1. **暗网社交网络分析（SNA / Dark Networks）**：内置 Brandes 介数中心性算法，自动识别全网结构洞桥梁节点。
2. **JSOC F3EAD 作战闭环**：全量事件与边严格标注 `Pre-F3EAD / Find / Fix / Finish / Exploit / Analyze / Disseminate`。
3. **Multi-INT 多源情报融合**：显式标注 `HUMINT / SIGINT / GEOINT / IMINT / DOMEX / TACTICAL / OSINT / INFERENCE`。
4. **CIA 竞争性假设分析（ACH）**：在案卷报告与图谱争议边中系统运用“证伪优先”矩阵。
5. **LOD 分层缩放与 RDF-Star 溯源**：支持宏观主线（`macro`）与案卷明细（`micro`）一键切换，每条三元组均带时间窗、置信度与原始信源。

---

## 目录结构

* **本体规范**：`ontology/onso_schema.json`
* **模块化分卷数据**：`data/meta.json` + `data/phase1.json` … `data/phase6.json`
* **编译与 SNA 分析引擎**：`scripts/build_viewer.py`
* **零依赖离线交互式知识图谱**：`viewer/graph.html`（直接浏览器打开即可）
* **六卷案卷级深度复原报告**：
  1. [第一卷：失踪、迁徙与隐匿机制 (2001.12 – 2005.8)](reports/phase1_dossier.md)
  2. [第二卷：十年情报狩猎 (2002 – 2010.8)](reports/phase2_dossier.md)
  3. [第三卷：目标核实与白宫生死博弈 (2010.8 – 2011.4.29)](reports/phase3_dossier.md)
  4. [第四卷：战术设计与秘密备战 (2011.3 – 2011.5.1)](reports/phase4_dossier.md)
  5. [第五卷：38 分钟实战逐层复原 (2011.5.2 00:30–01:08 PKT)](reports/phase5_dossier.md)
  6. [第六卷：验尸、海葬、47 万份解密档案与余波终审 (2011.5.2 之后)](reports/phase6_dossier.md)

## 重新编译图谱
```bash
~/.pyenv/versions/3.10.14/bin/python3 scripts/build_viewer.py
open viewer/graph.html
```

---

## Benchmarks & Competitions（预测情报赛道）

本体之外，本仓库同时承载 ONSO 的对外基准测试（预测市场、时序、SemEval 情报任务）。入口路由见 [FEATURE_MAP.md](FEATURE_MAP.md)；多机协作与提交台账见 [HANDOFF.md](HANDOFF.md) / [SUBMISSIONS.md](SUBMISSIONS.md)。

| 赛道 | 状态（2026-12-26） |
|---|---|
| **SemEval 2027 Task 9**（新闻框架分析，ST1 多标签） | EN 融合 val `0.4032`（d1）；四语言 EN+BG 双伪标蒸馏 overall `0.4526`（PT `0.5259`/RU `0.5240`，EN/BG 略退）；**test 工具链已就绪**（`predict_st1.py` + 提交校验，官方 trial 数据 249 段 0 错配）；dev gold 01-15，ST1/2a test `01-19→01-27`（暂定，官方站 12-26）；BG/PT/RU 阈值待重训复验 |
| **AgentRisk（SemEval 2027 Task 10）**（AI 风险评估） | 组装系统 dev：ST1 MAE `0.1818`（超 GPT-6 0.203）/ 2a `0.8823` / 2b `0.7949`；test 01-10 |
| **CLEF CheckThat! 2027 Task 2/4**（媒体画像/时序框架） | 已注册（第 20 队），等数据发布 |
| **ForecastBench**（真实未来事件预测） | 12-20 轮已投（Stat+Hybrid 邮件通道）；bucket 待 FRI 下发 |
| **Metaculus / Manifold**（预测市场） | bot 常驻；每日 launchd 巡检结算 |
| **DataCrunch #2**（时序 alpha） | v2.1 权重 (0.50/0.25/0.25)；迭代 #1 收口 |
