# SBO v1.0 & ONSO v5.0 — Controlled 8k/2k Official CV & ACH Diagnostic Report

- **Validation Split**: Official CrunchDAO `X_train.parquet` (`ID 0..7999` train, `ID 8000..9999` holdout = **2,000 real series**)
- **ONSO v4.7 (Baseline, Cloud 60.82%)**: **61.35%** TS-AUC (`33,143` pts/s 1-core)
- **ONSO v5.0 (SBO Regime-Gated MoE)**: **62.01%** TS-AUC (`5,830` pts/s 1-core, det_diff=`0.0`)
- **Net Controlled Gain**: **`+0.66%`** TS-AUC

## 1. Per-Regime TS-AUC Breakdown (SBO DGP Taxonomy)

| DGP Regime | Val Series | ONSO v4.7 TS-AUC | ONSO v5.0 TS-AUC | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `R1_LINEAR_AR` | 646 | 63.58% | 63.85% | +0.27% |
| `R2_GARCH_VOL` | 129 | 60.42% | 61.27% | +0.86% |
| `R3_HEAVY_TAIL` | 286 | 59.83% | 58.79% | -1.04% |
| `R4_WEAK_NOISE` | 939 | 60.12% | 61.45% | +1.33% |

## 2. 5-Hypothesis ACH Attribution on True Breaks (Val 2,000 Series)

| Break Hypothesis | Top Trigger on True Breaks | Top Trigger on No-Break Series |
| :--- | :---: | :---: |
| `H1_LEVEL_BREAK` | 195 | 228 |
| `H2_SCALE_TAIL_BREAK` | 177 | 110 |
| `H3_DYNAMICS_BREAK` | 2 | 4 |
| `H4_VOL_STRUCTURE_BREAK` | 410 | 342 |
| `H5_SHAPE_DISTORTION` | 223 | 309 |
