# Structural Break Ontology (SBO v1.0) & ONSO v5.0 Design Spec

- **Date**: 2026-12-18
- **Status**: Ready for Review
- **Target Competition**: CrunchDAO ADIA Lab Structural Break Challenge: Real-Time Edition (`structural-break-real-time`, project `onso-v44`)
- **Baseline to Beat**: ONSO v4.7 (`Submission #4`, Run `#148776`, Official Cloud `TS-AUC = 60.82%`, Local 1k Holdout `60.22%`)
- **Primary Goal**: Push Official Cloud TS-AUC toward **64–68%+** while establishing a formal, reusable **Structural Break Ontology (`ontology/sbo_schema.json`)** and an explainable **ACH Diagnostic Report**.

---

## 1. Problem Statement & Motivation

In Submissions #1–#4 (`53.90%` → `54.44%` → `52.24%` → `60.82%`), we validated empirically on 10,000 official CrunchDAO training series that:
1. Raw-series statistics (`mean`, `var`, `KS` on `x_t`) are blinded by strong autocorrelation and non-stationary drift (`~51–52%` single-feature AUC).
2. Whitening the series via historical `AR(12)` + `ARCH(5)` and tracking **signed** predictive-error explosion (`log(u_t^2)`) jumped cloud TS-AUC by `+6.38%` (`54.44%` → `60.82%`).
3. However, a single global MLP still blends fundamentally different data-generating processes (DGPs) — calm white noise, strongly autocorrelated linear AR series, GARCH volatility-clustered series, and heavy-tailed jump series — into one weight space, and omits orthogonal break mechanisms (online AR coefficient drift, innovation distribution shape distortion).

**ONSO v5.0** solves this by grounding the streaming engine in an explicit **Structural Break Ontology (SBO v1.0)**: every series is first profiled into a soft DGP regime membership vector, evaluated causally across 5 orthogonal Analysis of Competing Hypotheses (ACH) channels, and routed through a pure-NumPy Regime-Gated Mixture of Experts (MoE).

---

## 2. Hard Constraints & Success Criteria

### Runtime & Platform Constraints
- **Pure CPU Stack**: `numpy`, `scikit-learn`, `joblib` only (zero exotic third-party packages).
- **Cloud Budget**: `gcp-cpu` (16 vCPU, 64 GB RAM), `INFER_PARALLELISM = 8`, `force_first_train = True`, total cloud run `< 15 min` (target 1-core inference throughput `>= 12,000 pts/s`, 8-core `>= 96,000 pts/s`).
- **Causality & Determinism**: Strictly causal (`infer` step `t` uses only `x_historical` and `x_online[:t+1]`), zero stride-flattening ties, bit-for-bit deterministic (`max_abs_diff == 0.0`, well below CrunchDAO's `1e-8` tolerance).

### Success Criteria
1. **Ontology Artifact**: Valid, machine-readable `ontology/sbo_schema.json` aligned with `ontology/onso_schema.json` conventions.
2. **Controlled CV Gate**: Strictly outperforms ONSO v4.7 on the identical **8,000-train / 2,000-val** official holdout split (exact Time-Stratified AUC) before cloud submission.
3. **Explainable ACH Diagnostics**: Generates `reports/sbo_ach_diagnostics_v50.md` breaking down TS-AUC by DGP regime (`R1`–`R4`) and break attribution by hypothesis (`H1`–`H5`).

---

## 3. Architecture Overview

```
x_historical (1,000–5,000 break-free pts)
        │
        ▼
┌──────────────────────────────────────────┐
│  1. DGPRegimeProfiler (sbo_engine.py)    │
│  • Fits AR(12), AR(1), ARCH(5) on full H │
│  • Computes R^2_AR, R^2_ARCH, kurt, skew │
│  • Outputs soft regime_probs (4-dim)     │
│  • Calibrates empirical null (mu, sd)    │
└───────────────────┬──────────────────────┘
                    │ baseline params + regime_probs
                    ▼
x_online stream ──► ┌──────────────────────────────────────────┐
(one pt at a time)  │  2. ACHEvidenceEngine (sbo_engine.py)    │
                    │  O(1)-per-step causal 46-dim vector:     │
                    │   • H1: Level / Mean Break (6)           │
                    │   • H2: Scale & Tail Explosion (12)      │
                    │   • H3: Linear Dynamics / AR Drift (10)  │
                    │   • H4: Volatility-Clustering Break (8)  │
                    │   • H5: Innovation Shape Distortion (6)  │
                    │   • Context: regime_probs + log1p(t) (4) │
                    └───────────────────┬──────────────────────┘
                                        │ 46-dim feature vector
                                        ▼
                    ┌──────────────────────────────────────────┐
                    │  3. RegimeGatedMoE (main.py, pure NumPy) │
                    │  • E_global: MLP(96,48,relu) + LR        │
                    │  • E_1..E_4: 4 regime MLP(48,24,tanh)    │
                    │  • p(t) = 0.50*E_global + 0.50*Σ w_k E_k │
                    └──────────────────────────────────────────┘
```

---

## 4. Detailed Component Design

### 4.1 Structural Break Ontology Schema (`ontology/sbo_schema.json`)
Defines three canonical sections:
1. **`dgp_regimes` (4 DGP Species)**:
   - `R1_LINEAR_AR`: Strong linear serial dependence (`|acf1| > 0.25` or `R^2_AR12 > 0.10`).
   - `R2_GARCH_VOL`: Conditional heteroskedasticity / volatility clustering (`arch1 > 0.12` or `R^2_ARCH5 > 0.05`).
   - `R3_HEAVY_TAIL`: Heavy tails / jump processes (`excess_kurtosis > 2.5` or `|skew| > 0.8`).
   - `R4_WEAK_NOISE`: Near-i.i.d. / weak-memory baseline (low scores across `R1`–`R3`).
2. **`break_hypotheses` (`H1`–`H5`)**:
   - `H1_LEVEL_BREAK`: Mean or drift shift in whitened innovations and raw level.
   - `H2_SCALE_TAIL_BREAK`: Signed predictive-error variance / MAD / tail exceedance explosion.
   - `H3_DYNAMICS_BREAK`: Linear AR parameter shift, residual whiteness breakdown (`ACF1/2` of `u_t`), or Hjorth mobility shift.
   - `H4_VOL_STRUCTURE_BREAK`: ARCH(5) log-volatility surprise and squared-innovation clustering break.
   - `H5_SHAPE_DISTORTION`: Streaming 5-quantile CDF shift (KS on `u_t`) and innovation skewness / symmetry break.
3. **`routing_policy`**: Softmax temperature, global-vs-regime blending weight (`0.50 / 0.50`), and minimum sample fallback threshold (`200` positive+negative samples per regime).

### 4.2 `DGPRegimeProfiler` (`sbo_engine.py`)
- **Input**: `x_historical: np.ndarray`.
- **Soft Regime Scoring**:
  - `s_ar = max(0.0, (R2_ar - 0.05) / 0.15) + max(0.0, (abs(acf1_h) - 0.18) / 0.25)`
  - `s_garch = max(0.0, (R2_arch - 0.03) / 0.10) + max(0.0, (arch1_h - 0.08) / 0.15)`
  - `s_heavy = max(0.0, (kurt_h - 1.5) / 3.0) + max(0.0, (abs(skew_h) - 0.5) / 1.0)`
  - `s_noise = max(0.2, 1.5 - 0.6 * (s_ar + s_garch + s_heavy))`
  - `regime_probs = softmax([s_ar, s_garch, s_heavy, s_noise] / temp)` with `temp = 0.7`.
- **Empirical Null Calibration**: Computes historical rolling-40 `log(mean(u12^2))` mean & std (`null_lmse_mu`, `null_lmse_sd`) plus historical 5-quantile grid `q_u = quantile(u12_h, [0.10, 0.25, 0.50, 0.75, 0.90])` for `H5`.

### 4.3 `ACHEvidenceEngine` (`sbo_engine.py`)
Pure Python + NumPy `O(1)` per-point update returning a **46-dim tuple** grouped explicitly by hypothesis:
- **H1 (6)**: `cum_umean`, `abs(ew_u_f)`, `abs(ew_u_m)`, `log1p(max(cusum_u_pos, cusum_u_neg))`, `abs(cum_raw_mean)`, `abs(ew_raw_mean_m)`.
- **H2 (12)**: `cum_lmse12`, `abs(cum_lmse12)`, `cum_lmad`, `cum_llog`, `lmse_f`, `lmse_m`, `lmse_s`, `lmse_fs`, `z_lmse_f`, `z_lmse_m`, `z_max_m`, `sr_u2_log`.
- **H3 (10)**: `cum_lmse1`, `cum_lmse12 - cum_lmse1`, `uacf1_norm`, `uacf2_norm`, `phi1_drift`, `phi2_drift`, `lmob_u`, `cum_raw_lvar`, `ew_raw_lvar_m`, `log1p(cusum_u2_pos)`.
- **H4 (8)**: `cum_arch_m`, `cum_arch_v`, `ew_arch_m`, `log1p(cusum_arch_pos)`, `ew_u2_acf1_shift`, `cum_tail95`, `cum_tail99`, `ew_tail95_m - 0.05`.
- **H5 (6)**: `ks_u_m`, `ks_u_f`, `max_ks_u`, `sign_asym_m`, `ew_skew_u_m`, `log1p(cusum_u2_neg)`.
- **Context (4)**: `p_ar`, `p_garch`, `p_heavy`, `math.log1p(t)`. *(Note: `p_noise = 1 - p_ar - p_garch - p_heavy`, omitted to avoid collinearity.)*

Also provides `explain_current_state() -> dict` for offline ACH diagnostic reporting (returns dominant regime, per-hypothesis normalized evidence scores `H1..H5`, and top triggered hypothesis).

### 4.4 `RegimeGatedMoE` (`main.py`)
- **`train(datasets, model_directory_path)`**:
  - Samples up to `300,000` stratified points across all `10,000` official series (pre-break, near-post-break, far-post-break, and no-break points).
  - Fits shared `StandardScaler` (`clip[-6, 6]`).
  - Trains **`E_global`**: `MLPClassifier((96, 48), relu, alpha=0.05)` + `LogisticRegression(C=0.3, class_weight="balanced")`.
  - Trains **4 regime experts** `E_0..E_3` (`MLPClassifier((48, 24), tanh, alpha=0.08)`): for each regime `k`, selects training rows with `regime_probs[:, k] >= 0.25` (or top 35% of rows by `regime_probs[:, k]`) so each expert specializes on its species with ample sample size (`~80k–120k` rows). If `< 200` rows or single class, falls back to `E_global` weights.
  - Exports all weights as **raw `float64` NumPy arrays** inside `resources/model.joblib` (`compress=3`).
- **`infer(datasets, model_directory_path)`**:
  - Loads pure NumPy arrays once, sets `INFER_PARALLELISM = 8`, yields calibrated `p(t) = 0.50 * p_global + 0.50 * sum_k(w_k * p_k)` in `[0, 1]` for every online point.

---

## 5. Module Layout & Deliverables

1. `ontology/sbo_schema.json` — Formal SBO v1.0 ontology definition.
2. `benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/sbo_engine.py` — `DGPRegimeProfiler` + `ACHEvidenceEngine`.
3. `benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/main.py` — Thin CrunchDAO entrypoint (`train`, `infer`, `INFER_PARALLELISM = 8`, pure-NumPy `RegimeGatedMoE`).
4. `benchmarks/crunchdao_sb/test_sbo_v50.py` — Unit tests covering schema validation, synthetic 4-regime profiling, strict causality, numerical edge cases, and `0.0` determinism.
5. `benchmarks/crunchdao_sb/evaluate_onso_v50.py` — 8,000-train / 2,000-val official holdout TS-AUC benchmark (`v4.7` vs `v5.0`) + automated `reports/sbo_ach_diagnostics_v50.md` generator.

---

## 6. Error Handling & Verification Plan

### Error Handling
- Short (`< 30` pts), constant (`var < 1e-10`), or `NaN/Inf` series fall back to `R4_WEAK_NOISE` prior and zero-innovation safe defaults.
- Singular `AR(12)` / `ARCH(5)` normal equations fall back to mean-only predictor via `LinAlgError` guard.
- Small-sample regime expert fallback in `train()` guarantees unit tests and reduced datasets never crash.

### Verification Gate (Before Cloud Push)
1. **Unit Tests**: `pytest` / `unittest` passes 100% (schema, 4-regime accuracy on synthetic DGPs, causality perturbation test, edge cases, determinism `max_diff == 0.0`).
2. **Controlled Official CV**: On identical 2,000-series real official holdout (`ID 8000..9999`), `ONSO v5.0` must beat `ONSO v4.7` on overall TS-AUC and maintain 1-core throughput `>= 12,000 pts/s`.
3. **Cloud Push**: `crunch push` (Submission #5) + `proj.runs.create(force_first_train=True, runtime_definition_name='gcp-cpu')` + verify cloud TS-AUC > `60.82%`.
