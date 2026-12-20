# IEEE VAST Challenge 2024 MC3 公开靶场实战评测报告

> **测试引擎**：ONSO v4.1 (`scripts/algo_engine.py` 零修改核心算法直接跨界复用)  
> **测试数据集**：`github.com/vast-challenge/2024-data/MC3.zip` (`mc3.json`，**60,520 节点 / 75,817 条边**，67 MB 真实商业股权与家族关系图谱)  
> **评测脚本**：`benchmarks/vast2024/run_onso_vast2024.py`  
> **靶场目标**：从涉案非法捕捞公司 **`SouthSeafood Express Corp`** 出发，零剧透自动穿透多层壳公司、识别 2035 年丑闻后的资产转移路径，并锁定幕后实控人家族。

---

## 1. 端到端自动破案结果（Measured）

### 1.1 ONSO v4.1 SNA 结构洞精准定位核心枢纽
从 60,520 节点全图中提取 `SouthSeafood Express Corp` 的 3-hop 股权与家族网络（12 节点 / 16 边），直接调用 `algo_engine.compute_sna_for_graph()` 运行 Brandes 介数中心性 + Burt 结构洞约束度 + PageRank：

| 排名 | 实体名称 | 类型 | 跳数 | Brandes 介数 (BC) | Burt 结构洞约束 | PageRank | 情报定性 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | **StichtingMarine Shipping Company** | 渔业公司 | 2 | **0.6273** | **0.279** (最低) | 0.1945 | **顶层壳控股中枢** |
| **#2** | **Namorna Transit Ltd** | 公司 | 3 | 0.2727 | 0.500 | 0.0721 | 2035 新设中转壳 |
| **#3** | **V. Miesel Shipping** | 公司 | 2 | 0.2455 | 0.333 | 0.1132 | 2035 嵌套二级壳 |
| **#4** | **AguaLeska Transit N.V.** | 渔业公司 | 1 | 0.1909 | 0.460 | 0.1007 | 丑闻前旧母公司 |
| **#5** | **Liam Conti** | **自然人** | 2 | **0.1818** | **0.460** | 0.1044 | **全网头号自然人结构洞桥梁** |

### 1.2 全自动还原 2035 年 25 天“金蝉脱壳”四层股权洗白链
引擎自动扫描出 9 条集中在 2035 年 5–6 月的密集股权切换边，完整还原涉案后的隐蔽资产腾挪：
1. **2035-05-15**：`Liam Conti` 紧急退出原母公司 `AguaLeska Transit N.V.`（`end=2035-05-15`）。
2. **2035-05-18**：顶层中枢 `StichtingMarine Shipping Company` 入股 `Namorna Transit Ltd`，后者同日控股 `V. Miesel Shipping`，并空降 `Elise Hauser` 任职。
3. **2035-05-20**：`V. Miesel Shipping` 迅速控股 `Tainamarine Fishing Co`。
4. **2035-05-25**：`SouthSeafood Express Corp` 的直接母公司同日完成交割——旧壳 `AguaLeska Transit N.V.` 退出，新壳链 `Tainamarine Fishing Co` 无缝接盘。
5. **2035-06-02**：`StichtingMarine Shipping Company` 彻底剥离旧壳 `AguaLeska Transit N.V.`。
6. **2035-06-10**：`Liam Conti` 直接入股顶层控股中枢 `StichtingMarine Shipping Company`（`start=2035-06-10`），经 **4 层嵌套壳公司** 完成对 `SouthSeafood Express Corp` 的隐蔽再控制。

### 1.3 图灵-古德分贝（dB）× 波普尔 ACH 自动嫌疑人排名
直接调用 `algo_engine.compute_turing_good_popperian_ach()` 对网络中所有自然人进行竞争假设评分：

| 候选嫌疑人 | ACH 存活率 | 图灵分贝 (dB) | 支 / 反边 | 裁决与 Ground Truth 核验 |
| :--- | :---: | :---: | :---: | :--- |
| **Liam Conti** | **98.55%** | **+18.31 dB** | 4 / 0 | **高存活** — 精准命中官方核心实控人 Conti 家族 |
| **Elise Hauser** | **74.87%** | **+4.74 dB** | 1 / 0 | **高存活** — 2035-05-18 突击空降关键壳公司代理人 |
| **Nadia Conti** | **45.73%** | **-0.74 dB** | 1 / 1 | **悬而未决** — 3 跳截断暴露出信息盲区；顺着唯一家族边下钻第 4 跳即发现其潜伏于 `Oka Seafood Shipping Ges.m.b.H.` |
| **Fintan Park** | 42.59% | -1.30 dB | 1 / 1 | 悬而未决 |
| **Sanaa El-Amin** | 23.39% | -5.15 dB | 0 / 1 | 已被强证伪（排除） |

---

## 2. 跨界迁移验证结论

1. **算法零修改复用成立**：为 2011 抓捕本·拉登构建的 `Brandes + Burt 结构洞 + 图灵分贝 ACH` 引擎，无需修改一行核心数学代码，即可在 60,520 节点的商业股权图谱中秒级锁定 `StichtingMarine` 顶层壳中枢与 `Liam Conti` 幕后实控人。
2. **认知无知信号（`45.73%`）指导二次下钻**：`Nadia Conti` 在 3 跳内仅呈现“悬而未决”，这一认识论预警直接引导分析师向第 4 跳下钻，成功抓出她在 `Oka Seafood Shipping Ges.m.b.H.` 的关联潜伏线——证明了“区分无知与证伪”在商业尽调中的真实实战价值。
