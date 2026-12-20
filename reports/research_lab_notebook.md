# ONSO Research Institute — Lab Notebook (ADIA Lab Structural Break: Real-Time Edition)

> **Methodology**: First-principles problem modeling → Oracle ceiling & error post-mortem → Falsifiable hypotheses → Controlled 8k/2k official holdout verification → Knowledge crystallization (compounding RSI loop).

---

## Live Cloud Scoreboard (Official CrunchDAO `structural-break-real-time`)

| Sub # | Version | Architecture | Local 2k CV | Cloud TS-AUC | Key Lesson Crystallized |
| :-: | :--- | :--- | :---: | :---: | :--- |
| #1 | v4.4 | Zero-training multi-channel LLR | — | `53.90%` | Cloud `force_first_train=False` skipped `train()`. |
| #2 | v4.5 | 20-feat raw EWMA + MLP(48,24)+LR | `54.29%` | `54.44%` | Raw-series stats are blinded by strong autocorrelation. |
| #3 | v4.6 | Adjacent sliding-window Z-score (stride=8) | — | `52.24%` | Small 101-series synthetic CV lied; dropping `online_vs_hist` + stride-8 ties hurt. |
| #4 | v4.7 | 38-feat AR(12)+ARCH(5) **signed** whitened innovations | `61.35%` | `60.82%` | **+6.38% leap**: AR whitening + signed predictive-error explosion (`log(u^2)`). |
| #5 | v5.0 | SBO v1.0 Logit-Aligned Regime-Gated MoE | `61.89%` | `61.88%` | **+1.06% leap (0.01% CV-LB gap!)**: Cross-regime logit alignment fixes MoE drift. |
| #6 | v6.1-CPU | 63-feat SN+HTW+Rank + Compiled HistGBDT × SBO-MLP MoE | `62.01%` | `62.17%` | **+0.29% cloud**: Shao-Zhang SN + HTW-GARCH + Compiled HistGBDT generalized even better on cloud than 2k CV. |
| #7 | v7.0 | 3-Paradigm: Causal FiLM-GRU+Neural-CUSUM (10-ep CPU) + Compiled HistGBDT + SBO-MLP MoE | `60.69%` (GRU solo) | `62.60%` | **+0.43% cloud (`62.5992%`, `determinism=PASS`, 2h43m)**: Paradigm jump works! |
| #8 | v7.1 | 2-Seed Cosine FiLM-GRU(64+80) + 3d Compiled HistGBDT + SBO-MLP MoE (Logit Blend) | `62.47%` (ref) | **`62.67%`** | **High-water mark (`62.6743%`, `+0.075%`, 3h59m, `determinism=PASS`)**. Competition is in `LATE_SUBMISSIONS`. |
| #9 | v8.0 | 4-Pillar Original Legendre-PIT + Self-Distilled Oracle + Pivotal-CUSUM Tree + `threadpoolctl(1)` | `61.57%` (PIT-GRU solo) | `62.32%` | **PRUNED (`-0.35%`)**, but **`threadpoolctl(1)` cut total time `3h59m -> 1h41m` (7x infer speedup!)**. Root cause: gave 67% weight to PIT/rank (incl. weaker 59.9% Piv-Tree) starving parametric SBO, plus soft-target `[0.55,1.0]` compressed Seed 2 logit scale. |
| #10 | **v8.1** | **Dual-Stream Orthogonal Fusion (`0.30` Original Legendre-PIT GRU + `0.20` Param-GRU + `0.32` 3d SBO-HGB + `0.18` SBO-MoE, Z-Logit, `threadpoolctl(1)`)** | **`62.80%`** | *Blocked (`Crunch not found`)* | **NEW LOCAL CV RECORD (`62.8004%`, `+0.27%` vs v7.1 `62.53%` CV, `t100 +1.00%`, `t400 +0.45%`)!** Passed 8/8 tests + `0.0` det + `33.6k pts/s`; CrunchDAO `LATE_SUBMISSIONS` backend returned `Crunch not found` on push. |

---

## Crystallized First-Principles Findings (Investigations #1 & #2)

1. **Horizon-Stratified Anatomy of the 61% → 69% Gap**:
   - At `t = 800..950`, our model ALREADY reaches **`68.72% – 74.53%`**!
   - The weighted TS-AUC drops to `61.88%` because `t = 10..150` carries ~38% of total active-series weight while scoring only `51.5% – 57.2%`.
2. **Low-SNR Regime-Shift Physics**:
   - Even with **Oracle `tau`** and 150–200 pure post-break points, single classical tests top out at `57–58%` (`mood 58.13%`, `w1_abs 57.88%`, `lmad_rb 57.51%`, `fligner 57.66%`).
   - Implication: Breaks are predominantly **subtle, low-SNR shifts** ($\delta \approx 0.15\sigma$). Optimal detection requires **exact statistical power** (zero sample-size dilution from pre-break points AND zero sample-size waste from short EWMAs).
3. **Metric Geometry of TS-AUC**:
   - Removing `log1p(t)` from tree models immediately gained `+0.38%` (`60.92% -> 61.30%`), because TS-AUC evaluates within each fixed `t` — any `t`-feature causes trees to waste splits memorizing `P(y=1 | t)`.
   - Uncalibrated sub-experts across DGP regimes cause cross-regime intercept drift; affine logit alignment (`(lk - mu_k)*(sd_g/sd_k) + mu_g`) turned SBO MoE from `-0.39%` into `+1.36%` monotonic gain.

---

## Active Research Hypothesis #3 (Exact Prefix-Sum Neyman-Pearson GLR/BOCPD Scan + Posterior Smoothing)

- **Hypothesis**: Fixed-alpha EWMAs throw away 80%+ of post-break observations, while cumulative `[0..t]` averages are diluted by `[0..tau]`. Computing the **exact vectorized prefix-sum split-point scan** $M(t) = \max_{0 \le k \le t-8} Z(k, t)$ and BOCPD marginal log-likelihood $B(t) = \log \text{mean}_k \exp(\frac{1}{2} Z(k, t)^2)$ across 8 whitened/rank additive channels (`u^2`, `|u|`, `log(u^2)`, `F_h(|u|)`, `(F_h(u)-0.5)^2`, `nl_u^2`, `haar_d2`, `arch_err`), combined with causal temporal posterior smoothing, will significantly improve mid- and early-horizon TS-AUC (`t = 50..400`) on pure CPU.
- **Falsification Criterion**: Must beat `61.89%` (v5.0) on the identical 8,000-train / 2,000-val official holdout split.

---

## Literature Review & Empirical Verdict (Cycle #4: 2024–2026 Top-Venue Papers)

| Paper / Method | Core Mathematical Mechanism | Empirical Verdict (`t=100` / `t=250` on 1,500 real series) | Decision |
| :--- | :--- | :---: | :---: |
| **Shao & Zhang / SNSeg (2025–2026)** — *Historical Self-Normalization (SN)* | Pivotal studentization via historical partial-sum variance $V_m = \frac{1}{m^2}\sum (S_j - \frac{j}{m}S_m)^2$; eliminates LRV bandwidth tuning | **`t=100`: `53.48%` (+0.99% vs `cum_lmse12` `52.49%`!)** / `t=250`: `58.29%` | **ADOPT** (directly fixes early-horizon cross-sectional calibration!) |
| **Horváth, Trapani, & Wang (2024/2025)** — *GARCH Quasi-Fisher Score* | CUSUM of $(u_t^2 - 1)u_{t-1}^2$ with Rényi boundary weights | `t=100`: `49.93%` / `t=250`: **`56.84%`** | **ADOPT** (orthogonal GARCH channel for mid/late horizons) |
| **Kalinke & Gavioli-Akilagun (NeurIPS 2025/2026)** & **Wei & Xie (JRSS-B 2026)** — *RFF-MMD / Kernel CUSUM* | Delay-embedded Random Fourier Features $\phi(u_t, u_{t-1})$ non-parametric MMD | `t=100`: `51.22%` / `t=250`: `55.33%` | **REJECT as standalone** (isotropic 48-dim RFF dilutes low-SNR scale shifts) |
| **Hypothesis #3 (Prefix-Sum GLR/BOCPD)** | Exact $\max_k Z(k,t)$ over candidate splits $k \in [0, t-8]$ | `t=100`: `-4.30%` (multiple-testing noise) / `t=250`: **`+2.58%`** | **CONDITIONAL ADOPT** (gate by horizon `t >= 180` or use SN-normalized CUSUM) |

---

## Cycle #5: ONSO v6.1-CPU (Submission #6)
- **Architecture**: 63-dim O(1) SBO+ACH (Shao-Zhang SN + HTW-GARCH QFS + Champion Rank Transforms + NL-AR3 + 4-Level Haar + Roll20 Vol, zero `log1p(t)`) + Dual-Paradigm Pure-CPU Ensemble (`55%` Vectorized-NumPy Compiled 2-Depth HistGBDT + `45%` Logit-Aligned SBO-MLP MoE, `INFER_PARALLELISM=12`).
- **Hard Red-Line Gate**: 8/8 unit tests PASS, `det_diff = 0.0`, 8k/2k official holdout = **`62.01%`** (new record vs `61.89%` v5.0 & `61.35%` v4.7; `R4_WEAK_NOISE +1.33%`, `R2_GARCH_VOL +0.86%`, `R1_LINEAR_AR +0.27%`).
- **Anti-Plateau Audit (Dao Rule)**: Pure-CPU point-wise feature engineering has now reached diminishing returns (`61.35% -> 61.89% -> 62.01%`). Next paradigm jump toward `66–69%+` requires end-to-end Causal Sequence Deep Learning (Dilated TCN / GRU on `opengpu` RTX 4090) stacked with this CPU engine.
