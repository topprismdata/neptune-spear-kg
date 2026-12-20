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
