# SDD ledger — plan: /Users/ghb/neptune-spear-kg/docs/superpowers/plans/2026-12-18-sbo-onso-v50.md

Pre-flight interface scan:
- Task 1 -> Task 2/3: `ontology/sbo_schema.json` (4 regimes, 5 hypotheses, 42+4=46 features) — aligned.
- Task 2 -> Task 3: `DGPRegimeProfiler` (`regime_probs`, `dominant_regime`, AR12/AR1/ARCH5/null params) — aligned.
- Task 3 -> Task 4: `ACHEvidenceEngine` (`update(point) -> 46-tuple`, `N_FEATURES=46`, `REGIME_NAMES`) — aligned.
- Task 4 -> Task 5: `main.py` (`train`, `infer`, `INFER_PARALLELISM=8`) vs `main_v47_backup.py` — aligned.
- Note: `/Users/ghb/neptune-spear-kg` is not a git repo; ledger serves as authoritative execution record.

Task 1: complete (tests: unittest test_sbo_v50.py -> 1/1 pass)
Task 2: complete (tests: unittest test_sbo_v50.py -> 3/3 pass)
Task 3: complete (tests: unittest test_sbo_v50.py -> 6/6 pass)
Task 4: complete (tests: unittest test_sbo_v50.py -> 8/8 pass)
Task 5: Ruling: Restore 7 accidentally dropped v4.7 H2/context features (lmad_m, llog_m, z_max_f, max_ew_absu_m, max_ew_tail95, acf1_h, kurt_h), drop noisy H3/H5 features (phi2_drift, ew_skew_u_m), and adjust MoE blend to 0.70 Global(ReLU+Tanh+LR) + 0.30 RegimeExperts — because controlled 8k/2k ablation proved v4.7 (61.35%) beat v5.0 (60.60%) due to those 7 dropped features plus small-regime overfitting (-2.45% on R2_GARCH_VOL) — cost if wrong: 1 extra 3-min local CV run.
Task 5: Ruling 2: Cap kurt_h at 20.0, increase regime-expert L2 regularization (alpha=0.5 for R1/R4, alpha=1.5 for R2/R3), and use 0.75 Global + 0.25 RegimeExperts — because per-regime table proved v5.0 already beat v4.7 on R1 (+0.50%), R2 (+0.04%), and R4 (+0.28%), with the entire regression isolated to R3_HEAVY_TAIL (-3.13%) due to heavy-tail overfitting in the R3 sub-expert — cost if wrong: 1 local CV run.
Task 5: Ruling 3: Adopt Logit-Aligned SBO Regime-Gated MoE (w_reg=0.50) on the clean 38 ACH-structured whitened features + 3-MLP Global Anchor — controlled 8k/2k ablation proved monotonic gain as w_reg rose 0.00->0.50 (60.82% -> 61.56%, +1.36% over v4.7's 60.20% on identical matrix) once cross-regime logit drift was eliminated and noisy H3/H5 features removed — cost if wrong: none (verified directly on 2,000 real holdout series).
Task 5: complete (final = Ruling 3; artifacts: main_v47_backup.py, evaluate_onso_v50.py, reports/sbo_ach_diagnostics_v50.md; Step 4 Cloud Push Gate BLOCKED: `Crunch not found` — LATE_SUBMISSIONS backend has no active crunch window, retry only if backend reopens; best local 8k/2k full-horizon CV = v8.1 62.8004% per HANDOFF §3A)
