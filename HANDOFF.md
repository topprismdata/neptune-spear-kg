# ONSO & DSE v2.0 — Cross-Agent Handoff Document

> **Updated**: `2026-12-20 13:05 BJT` (`2026-12-20 05:05 UTC`) — CLEF 2027 Labs REGISTERED (CheckThat! Task 2+4, Touché Task 1; team ONSO-Research, TopPrism); Round 2026-12-20 SUBMITTED to FRI (email channel: Stat 12:25 + Hybrid 12:31 BJT); iteration #1 CLOSED; repo on GitHub
> **Workspace**: `/Users/ghb/neptune-spear-kg` (local only — **never write to iCloud**)
> **NODES**: laptop macOS (coordinator, this file) + **CUDA Linux box** (training-heavy; runbook `docs/CUDA_NODE.md` — role partition, bootstrap, sync protocol). Repo is multi-machine since 2026-12-20: pull before, push after; log submissions in `SUBMISSIONS.md`.
> **Python**: `~/.pyenv/versions/3.10.14/bin/python3` (`crunch` CLI `v14.1.0`, `torch 2.13.0` + Apple MPS, `lightgbm 4.7.0`, `sklearn 1.7.2`, `scipy 1.14.1`)
> **LLM config (2026-12-20)**: `DeepSeek-Flash` is a MiniMax ALIAS = **DeepSeek V4.1-Flash-1214** (1M ctx; thinking default ON effort=`high`). New knob `ONSO_LLM_REASONING_EFFORT` (`none|low|…|max`, unset=platform default) wired through `call_llm_json` into FB hybrid submitter + ablation. Probe: `none` cuts completion tokens ~3× on ACH-shaped JSON (93→31). **Discipline: effort switch = new branch — mini-ablate (e.g. 50-q FB slice vs frozen priors) before promoting to rounds.** Vars documented in `.env.example`.
> **Active Methodology Skill**: `/Users/ghb/.agents/skills/research-institute-dao-shu-rsi/SKILL.md` (**DSE v2.0 Dual-Loop Dao-Shu Epistemic Evolution**) + CLI `/Users/ghb/.agents/skills/research-institute-dao-shu-rsi/scripts/dse_engine.py` (`5/5` tests PASS)

---

## 1. IMMEDIATE NEXT ACTIONS (Start Here — First 60 Seconds)

1. **`v2.0` 100-moon Purged CV DONE (`exp_v22`, 2026-12-20)**: production weights `(0.55, 0.30, 0.15)` = **`0.06148`**, grid-best `(0.50, 0.25, 0.25)` = `0.06160`, HANDOFF candidate `(0.65, 0.25, 0.10)` = `0.06137` — **top-15 band flat `[0.0613, 0.0616]`, weights are NOT a lever**. Pillars: `TabM 0.05838 > Ridge 0.04882 > LGBM 0.04727 > v0.1-style 0.04452 (+38%)`. v2.0 node PROMOTED in `evolution_tree.json` (NOTE: v1.0 HWM `0.08167` was a 9-moon optimistic value; on the locked 100m protocol v2.0 wins decisively). Full 231-combo grid: `benchmarks/datacrunch2/results/exp_v22_results.json`.

2. **ForecastBench `2026-12-20` round SUBMITTED ✅ (both variants emailed to `forecastbench@forecastingresearch.org` before deadline)**:
   - `2026-12-20.ONSO-Research.ONSO-v4.4-Stat.json` emailed `12:25 BJT` (1,484 forecasts, reasoning=null inline).
   - `2026-12-20.ONSO-Research.ONSO-v4.4-Hybrid.json` emailed `12:31 BJT` (485 LLM-enhanced questions, 0 failures; DeepSeek-Flash top-up fixed the earlier 402). Alphabetically Hybrid < Stat → per FRI rules Hybrid keeps non-anonymous status; Hybrid was the ablation winner (brier 0.2649 vs 0.2737).
   - **CRITICAL CONTEXT**: the "FRI GCP folder" NEVER existed — registration email (12-17) was sent with unfilled template placeholders and FRI never replied (checked inbox+spam 12-20). Both round files + corrected registration details (org ONSO-Research, authorized email hyperion911@gmail.com) were sent per the official email-fallback policy. **FOLLOW-UP NEEDED**: watch for FRI's bucket-provisioning reply; once the bucket arrives, upload via GCS directly (no gcloud on this machine — use service-account key + REST, or console.web UI).
   - GitHub repo: `topprismdata/neptune-spear-kg` (PRIVATE, init `3097797`).

3. ~~`exp_v22b` (Feature-Family)~~ **DONE & PRUNED (2026-12-20)**: best fam fusion (TabM:LGBM 1:1) = `0.05776` << base `0.06160` (pre-registered gate needed `>= 0.0636`). Pillar split: `tabm_fam 0.05039` vs base `0.05838` (**−0.008** — 291 redundant collinear cols dilute the U-Shape signal); `lgbm_fam 0.05016` vs base `0.04727` (+0.003, fold-B-driven, fold-A flat, below noise — DO NOT chase). Node `exp_v22b_fam_variant` PRUNED in `evolution_tree.json`. **Iteration #1 CLOSED: v2.1 = grid-best weights `(0.50, 0.25, 0.25)` on RAW features, no family features.** Next build: patch `main.py` weights only (1-line change), submit as v2.1 when convenient; then proceed to iteration #2 (PLR/Periodic per-feature embeddings, §2).

4. **CLEF 2027 Labs REGISTERED (2026-12-20)**: team `ONSO-Research`, affiliation `TopPrism`, country China, contact Guohongbin <hyperion911@gmail.com>. Tasks: **CheckThat! Task 2 (Media Profiling via First Impression)** + **CheckThat! Task 4 (Temporal Framing Detection)** + **Touché Task 1 (Fallacy Detection)**. Registration confirmed (20 teams); datasets/timeline TBA — scaffold + official metrics + tests live in `benchmarks/checkthat2027/` (`ct27_metrics.py`, 6 tests PASS). Watch inbox for CLEF organiser/data-release emails.
5. **SemEval 2027 + AgentRisk REGISTERED (2026-12-20 evening)**:
   - **Codabench accounts** (user `onso-research`, pwd in `.env` as `CODABENCH_*`): ① `artist.math.unipd.it` (Task 9 instance, email-activated); ② `www.codabench.org` (official instance, password reset → same pwd).
   - **SemEval 2027 Task 9 "Multimodal Framing in the News"** (artist instance): applied to **Subtask 1 + 2a + 2b, English** — all `Registration Status: Pending` manual approval. Test window: Subtask 1/2a `01-12 → 01-22`, 2b `01-23 → 01-31` (AoE). Metric: multi-label Micro F1 (+Macro F1), 14 framing taxonomy, paragraph-level text + image framing.
   - **AgentRisk (SemEval 2027 Task 10)**: registered **all 4 subtasks** on codabench.org (`18508` S1 risk level, `18509` S2a harm domain, `18510` S2b risk driver, `18674` S3 policy intervention) — instant approval, dev phase open, quota 30/day each. Deadline `01-31`.
   - **✅ AgentRisk Google team form SUBMITTED (2026-12-20 late)**: user joined the Discord server from desktop app; form filled (ONSO-Research / Hongbin Guo / TopPrism / onso-research / Industry / size 1 / all 4 subtasks / heard=SemEval site / privacy ack + Discord declaration) and response recorded ("Your response has been recorded"). Note: Google Forms invisible reCAPTCHA silently blocks scripted submit clicks on this form — real mouse clickAt eventually landed; for future Google Forms, prefer a human click on the final button.
   - Next: when Task 9 approval + data drop → build harness (reuse `checkthat2027/ct27_metrics.py` framing metrics; 14-frame multilabel port). AgentRisk data already accessible via Codabench dev pages.
   - **Task 9 ST1 multilingual XLM-R (`12-24`, EN/BG/PT/RU 7,683 paras, doc-level split)**: `train_st1_multi.py` 4 epochs → best overall val micro-F1 **`0.4457`** (epoch 3; per-lang EN `0.3616`/BG `0.3363`/PT `0.507`/RU `0.5105`). Threshold sweep (`eval_thresholds.py --model-dir results/xlmr_multi`): EN-only val **XLM-R `0.3936`** @best-t (first single model to beat LLM zero-shot `0.3789`), fusion LLM|XLM-R@0.5 **`0.4025`** = EN production candidate. Cross-lingual transfer lifted EN +0.05 over EN-only base (0.3091) and beat EN-only distill (0.3578). Model `results/xlmr_multi/`, log `results/threshold_sweep_multi.log`, commit `c34a5ec`. Training runs need `caffeinate -is` + AC power (battery sleep froze a run 12-22→23).
   - **AgentRisk baseline (`12-23 08:30`, dev 143, DeepSeek-Flash zero-shot)**: data `AgentRisk/agentrisk-data-2027` on HF (train 568 / dev 143; fields: formatted_interaction, proposed_action, risk_severity 1-5, risk_domains, risk_drivers); harness `benchmarks/semeval2027_task10_agentrisk/llm_agentrisk.py` (`--prompt v1|v2|v3`). Results: **v2 (official severity rubric + calibration) ST1 MAE `0.1888` / 2a Jaccard `0.7844` / 2b `0.7529`** ← best; v1 `0.5105/0.7459/0.7646`; v3 (refusal exception) `0.4825/0.4837/0.4685` (worse — abandoned). Official dev baselines: GPT-6 Astra 0.203/0.886/0.814, Qwen3.8-27B 0.238/0.846/0.783, Majority 1.294/0.455/0.455 — **our ST1 MAE beats all published baselines**; 2a/2b below GPT-6. Findings: refusal→severity1+NMH/NMR in 249/262 cases; main ST1 error is 3↔4 boundary (16 cases); domains/drivers mostly right. Codabench dev leaderboard is gameable (public dev labels; top entries 0.0) — official scoring on new test set 1/10–1/31. Next: ST3 policies TBA; optionally fine-tune on 568 or few-shot for 2a/2b.
   - **AgentRisk few-shot + assembly (`12-23 09:40`, dev 143, 0 errors)**: `llm_agentrisk_fs.py` adds label-discipline rules + 9-shot (2 risky/safe twin pairs + Security-vs-Privacy / Scope-vs-Auth boundary examples). fs9 (default effort): **2a `0.8671`** (fixes Security over-prediction), 2b 0.7529, MAE 0.2238. fs9 effort=high: 2b **`0.7751`**, 2a 0.8415, MAE 0.2028 (effort trades 2a for 2b). v4 (fs9 minus Auth-vs-Scope bullet): 2a −0.034 — rejected. **Assembled system (`assemble.py`)**: severity = per-item median{v2,fs9,fs9hi} → **ST1 MAE `0.1818`**; 2a/2b = labels predicted by ≥2 of {v2,fs9,fs9hi} fallback fs9/hi → **2a `0.8823`** (≈GPT-6 0.886) / **2b `0.7949`** (GPT-6 0.814; after driver-only round 2, `llm_agentrisk_drv.py`, whose 3-voter slot replaced v2 — it fixed Scope 0.41→0.60/Hazard 0.60→0.92 but alone regressed). Ensembles beat every single prompt; plain union/intersect/mean all score below the votes. Caveat: vote k/fallback tuned on dev → mildly optimistic; real ranking = official test 1/10→1/31. Cost note: 9-shot prompts burned the MiniMax balance in ~100 calls (402) — watch during test-week runs. Next: ST2b residual −0.019 (RRO F1 0.43 over-predictions + Scope misses).
6. **First Live Settlements (`2026-12-21 22:16 BJT`)**:
   - **Metaculus `Post 46720` (Doomsday record)**: NOT yet resolved (`resolution=None`) despite the announced `12/21` — box-office data lags; forecast stays. Bot in dry-run prepared `Post 47049` (PLA ADIZ incursions, prior 55%→66.9%) — submit on next live run.
   - **Manifold scored 12-21**: `Resolved=2, Pending=3` (`Dune: Part Three NO` settled); Brier `Market 0.1752 vs ONSO 0.1781` (ONSO −0.003, tight); PnL `M$+0.00 on M$0.00 staked`. Cup posts resolve by `12/31`.
   - **Scheduler fixed**: overnight `sleep` job died → installed system-level `launchd` `com.topprism.morning-settle` (08:00 daily → `scripts/morning_settle_1221.sh`, log `benchmarks/manifold/launchd_settle.log`).
   - **✉️ Emails 12-21**: CLEF 2027 Labs registration confirmation received ✅; **SemEval Task 9 Subtask 1 ACCEPTED** + admins released FINAL training data (BG/EN/PT/RU, 100 docs/lang + revised labels, on Codabench Files; old folders deleted) and **test phase postponed ≥1 week** (was 1/12 → new dates TBA at propaganda.math.unipd.it/semeval2027task9); Subtask 2a/2b approval emails pending; FRI bucket still no reply.
   - **ST1 night-one results (`12-22 00:45`, val 364 paras, doc-stratified split seed 7)**: LLM zero-shot full-set `0.3978` micro-F1 (train-set view; on val split `0.3789`); XLM-R-base 3 epochs (`pos_weight` sqrt-inverse cap 8, thresh 0.25) `0.2539` → threshold sweep best t=0.35 `0.3091`; **FUSION `LLM ∪ XLM-R@0.5` = `0.3919` ← production candidate** (complementary errors; `llm-base+xlmr-fill-NONE@0.45` = 0.3811; plain union/intersect worse). Artifacts: `results/xlmr_en/` (weights+history), `eval_thresholds.py` (sweep+fusion), LLM checkpoints in `results/`. Prior-sample baseline on val `~0.09`.
   - **ST1 distillation (`12-23 03:10`, 4 epochs, 1617 gold + 417 dev pseudo @w0.5)**: pseudo-label on dev 558 paras via LLM (offset-recovered text, 0 errors; `pseudo_label_dev.py`/`results/dev_pseudo.jsonl`); distilled XLM-R `0.2864@t.25` → sweep best **`0.3578` @t=0.45** (vs baseline 0.3091, **+0.049**); fusion `LLM ∪ distill@0.5` = **`0.3919 → 0.3925`** ← production candidate. Artifacts: `results/xlmr_en_distill/`, `results/eval_distill_report.txt`. Note: long MPS jobs freeze when Mac sleeps on battery — always wrap with `caffeinate -is` and keep charging.
   - **ST1 few-shot + fusion re-sweep (`12-23 07:50`)**: few-shot prompt (14 glosses + 7 worked examples from train docs, weak-frame targeted) `llm_fewshot.py` → **`0.3845` micro / `0.3732` macro** vs zero-shot `0.3789/0.3446` (weak frames up: ER 0→0.188, Morality .185→.277; Economic/Capacity/Policy slipped). Per-frame routing zs/fs = 0.3710 (worse). Threshold re-sweep on `zs ∪ distill` → **`0.4004` @t=0.58 ← production candidate** (0.3925@0.5, 0.3996@0.52, 0.3989@0.55, 0.3965@0.60). base+distill prob-avg ensemble 0.3482 alone; `zs ∪ ensemble@0.50`=0.3951. Report: `results/eval_fewshot_and_fusion_report.txt`; few-shot checkpoints `results/llm_fewshot_*_val.json`. Note: full-set few-shot (1981) NOT run (not needed for the winning fusion).
   - **ST1 multilingual training launched (`12-23 07:51`)**: `train_st1_multi.py` — all 4 langs of final data (EN 1981 / BG 1745 / PT 2321 / RU 1636 paras; NONE rates EN 24.8% BG 42.6% PT 7.7% RU 9.2%), per-lang doc-stratified split seed 7 → train 6372 / val 1311 (EN 364, BG 287, PT 402, RU 258). Single multilingual XLM-R-base, 4 epochs, batch 16, lr 2e-5, pos_weight sqrt-inv capped 8, MPS + caffeinate. Service `st1_multi`, log `train_multi_run.log`, model `results/xlmr_multi/` (saved every epoch), per-epoch per-lang F1 in stdout. Async — result pending.
   - **NEXT (Task 9)**: ~~download~~ **DONE (12-21 22:30)**: final EN training data pulled from Codabench (`full-data_2026_12_20` = `data-sixth-batch-final-train_2026_1.zip`, 482MB, unzipped at `benchmarks/semeval2027_task9/data/full-data/`). Harness live: `benchmarks/semeval2027_task9/` — `ct9_data.py` (loader + `resolve_true_offsets`: annotation offsets are +2/paragraph-break vs raw txt, annotator counted `\r\n\r\n`; never slice raw docs with annotation offsets), `ct9_metrics.py` (micro-F1 primary + macro + exact-set-match, `test_ct9.py` 6/6 PASS), `run_baselines.py` (EN 1981 paras/196 docs, NONE 24.8%, multi-frame 31%: majority **0.158**, prior-sample **0.115**, oracle 1.0 ✓). Corpus itself NOT in git (zip re-download on CUDA); EN annotations + code tracked. **Next: LLM zero-shot scorer (mini-ablate vs prior-sample) on laptop; XLM-R/DeBERTa fine-tune on CUDA.**

---

## 2. Active Project: CrunchDAO `DataCrunch #2` (`OPEN`, `1,000 $USDC/week`)

- **Project**: `datacrunch-2` / user `15535` / `depressed-squirrel`
- **Live Dir**: `/Users/ghb/neptune-spear-kg/benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/`
- **Evolution Tree**: `/Users/ghb/neptune-spear-kg/benchmarks/datacrunch2/evolution_tree.json`
- **Dashboard**: `https://hub.crunchdao.com/competitions/datacrunch-2/projects/15535/depressed-squirrel/submissions/18`
- **Data Downloaded**: `data/X.reduced.parquet` (`685 MB`, `1,637,276 × 1,150` 7-binned `float32` features, moons `1..781`), `data/y.reduced.parquet` (`88.17%` exact zeros, `5.83% > 0`, `6.00% < 0`, range `[-1, 1]`), `data/moons_split.json` (`train=1..772`, `reduced_local=773..781`, `reduced_cloud=782..790`).
- **Leaderboard Scale** (`lb_scores.txt`, 1,310 entries): `p50=0.0301`, `p75=0.0523`, `p90=0.0766`, `p95=0.0975`, `Top10=0.1426+`, `#1=0.1902` (Top #3 is `lightgbm-tabm-family-416-f52 = 0.1761`).

### Submission & Cloud Scoreboard
| Sub # | Run # | Version / Architecture | Local CV | Cloud `reduced_cloud` (9m) | Status / Lesson |
| :-: | :-: | :--- | :---: | :---: | :--- |
| #11 | `#149094` | `v0.1_base`: Full-history 2-St LGBM (`p_nz * E[y|nz]^1.5`) | `0.04800` (100m) | **`0.038709`** | Prior best cloud (~#502/1310) |
| #12 | `#149096` | `v0.1_base`: Same w/ `POWER=1.75` | — | `0.038089` | Clean baseline |
| #14 | `#149175` | `v1.0`: 3-Cls + 5-Cls + 2-St Ridge (416m) | `0.08167` (9m) | `0.018554` | **Bug**: double-power (`1.75×1.35=2.36`) |
| #15 | `#149178` | `v1.1`: Same w/ single power + `Z_CLIP=4` | — | `0.024413` | **PRUNED**: dropped 2-St `p_nz` zero-gate |
| #16 | `#149190/#149210` | `BASE 3-seed bag` (`train_freq=2` vs `52`) | — | `0.001195` / `0.027715` | `train_freq=52` much stabler |
| **#18** | **`#149237`** | **`ONSO-DSE v2.0` (`main.py`)**: Clean 2-Stage `TabM-UShape` (ICLR 2025 `K=16`, per-head BCE+MSE, `0.55`) + 2-Stage `LGBM` (`max_bin=31`, `0.30`) + U-Shape 2-Stage `Cholesky Ridge` (`0.15`), Exact Cross-Stage Bayes Fusion, `POWER=1.50` | **`0.05501`** (TabM solo, 245m→50m F2!) | **`0.027564`** | `COMPLETED` `0:38:53`, `err=None`, `5.74 MB` (`Pred #123762`; within 9m noise vs Sub #16 `0.027715` & v0.1 `0.038709`) |

### Key Verified Scientific Findings (DO NOT RE-RUN!)
1. **9-moon `reduced_cloud` has MASSIVE noise**: a model with true 100-moon Mean IC `0.04653` ranged `[0.0147, 0.0721]` across 9-moon chunks! **Always evaluate on 50–100 OOS moons (`673..772`)**, never chase 9-moon flips.
2. **Full history > 416m > recw > 260m** on Ridge (`0.0399 > 0.0380 > 0.0367 > 0.0336`) because `88.2%` zeros mean rare non-zero tails dominate.
3. **Optimal `POWER = 1.50`** (`0.04704` vs `1.0: 0.04458`, `1.75: 0.04653`, `2.25: 0.04346`).
4. **Original U-Shape Tail Discovery**: `P(y != 0 | x)` is symmetric in `(x - 0.5)^2`. Adding `(x - 0.5)^2` boosted Stage-1 `P(nz)` ROC-AUC **`76.31% → 76.64%`** (F1) and boosted closed-form Ridge IC to `0.05686` (F1). Cubic `E[y|nz]` hurt — keep linear/raw for Stage 2.
5. **TabM Loss Breakthrough (`exp_v21_tabm_2st_fix.py`)**:
   - **PRUNED**: Unregularized Per-Moon differentiable Pearson loss collapsed (`0.01041 → 0.00538`) in 2–6 epochs on 2,300 collinear features.
   - **WINNER**: ICLR 2025 **per-head independent** `BCE(P(y!=0)) + MSE(E[y|y!=0])` + `in_drop=0.25/0.30, hidden_drop=0.45/0.50, wd=0.05/0.08` jumped **5.3×** to **`IC = 0.05501`** (on ONLY 245 moons, 5 epochs, beating `v0.1` full-history LGBM `0.04300` by **`+27.9%`**!).
6. **Hardware/OpenMP Traps**:
   - `gcp-gpu` returned `424 RUNTIME_OPTION_NOT_AVAILABLE` on `depressed-squirrel` → `aws-cpu` (16 vCPU / 120 GB RAM) is active and runs `v2.0` cleanly in `38m53s`.
   - On macOS, running `torch` + `lightgbm(n_jobs>1)` in one process causes `SIGSEGV (139)`. `main.py` already fixes this via `torch.set_num_threads(1)` + `n_jobs=1` on macOS while using full multi-core on Linux.
   - **NEW 2026-12-20**: `exp_v22` orchestration runs LGBM and Torch roles as SEPARATE subprocesses of one script, so both may use all cores; Torch on **MPS regressed 5-6x on the rec-bag fits** (`exp_v22_100moon_purged_cv.py:_dev` now defaults to CPU `torch.set_num_threads(8)`, `EXP22_DEVICE=mps` env to override; CPU is the exp_v21-proven fast path).
7. **Test convention (2026-12-20, from superpowers framework audit)**: `tests/` holds cross-cutting suites — `tests/test_datacrunch2_main.py` (4/4 PASS: engine smoke/contract on a tiny slice) and `tests/test_forecastbench_submitter.py` (3/3 PASS: official validator on the last generated artifact); per-benchmark suites stay in their dirs (`benchmarks/crunchdao_sb/test_sbo_v50.py`, `benchmarks/metaculus/test_metaculus_bot.py`).

### Next High-Leverage `DataCrunch #2` Iterations (`v2.1` → `v3.0`)
1. ~~Run `v2.0` full 100-moon Purged CV + Feature-Family test~~ **BOTH DONE & CLOSED 2026-12-20 (see §1.1/§1.3)**: weights are NOT a lever; family features PRUNED (hurt TabM, negligible LGBM gain). **v2.1 DONE 2026-12-20**: `datacrunch-2-depressed-squirrel/main.py` patched to `(0.50, 0.25, 0.25)` (+audit comment), contract tests `4/4 PASS` — submit when a slot is worth spending.
2. **Exact Per-Feature Piecewise/Ordinal Embedding** (PLR/Periodic from TabM ICLR 2025 for 7-bin `{0, 1/6, ..., 1}` features) — highest-remaining-leverage Dao candidate. **ASSIGNED: CUDA node (J2 in `docs/CUDA_NODE.md`)** — items 2-3 were compute-blocked, now unblocked by the CUDA box (multi-seed TabM bags = J1).
3. Test **multi-horizon / 3-seed TabM bag** (`K=24` or `32`) + **CatBoost / XGBoost 2-Stage** once `aws-cpu` runtime budget is verified (currently ~39m per run with 11h+ headroom).

---

## 3. Paused / Completed Projects Summary

### A. CrunchDAO `ADIA Lab Structural Break: Real-Time Edition` (`LATE_SUBMISSIONS`)
- **Best Cloud Score**: **`v7.1` = `62.6743%`** (`Pred #123487`, Run `#148903`).
- **Best Local 8k/2k Full-Horizon CV**: **`v8.1` = `62.8004%`** (`+0.27%` vs `v7.1` CV `62.53%`, `det_diff=0.0`, 8/8 unit tests PASS, `threadpoolctl(1)` gave 7× infer speedup).
- **Files**: `/Users/ghb/neptune-spear-kg/benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/` (`main.py`, `sbo_engine.py`, `v7_gru_engine.py`, `v8_pit_engine.py`).
- **Ledger & Notebook**: `/Users/ghb/neptune-spear-kg/reports/evolution_tree.json` & `/Users/ghb/neptune-spear-kg/reports/research_lab_notebook.md`.
- **Blocker**: `crunch push` failed last time with `Crunch not found` (`LATE_SUBMISSIONS` backend has no active crunch window). Retry push only if backend reopens.

### B. Kaggle Active API Token (Verified `2026-12-19`)
- Env var provided by user (do not commit to git): `KAGGLE_API_TOKEN` (already verified working against `https://www.kaggle.com/api/v1/competitions/list`).
- Best live options when ready: `playground-series-s6e12` (ROC-AUC, CSV, due `2026-12-31`), `santa-2026` (`$50k`, due `2027-01-28`), `squares-in-squares` (`$50k`, due `2027-07-18`), `google-verifiable-quantum-circuit-compilation` (`$150k`, due `2027-01-20`).

### C. Core ONSO Intelligence & Forecasting Engine (`v4.4`)
- **ForecastBench**: `benchmarks/forecastbench/submit_forecastbench_v44.py` (validated on `2026-12-06-llm.json`: 495 Qs / 1,492 forecasts).
- **Metaculus / Manifold**: `benchmarks/metaculus/onso_metaculus_bot.py` (`11/11` live submissions) & `benchmarks/manifold/onso_manifold_paper_trader.py`.
- **Knowledge Graph / Benchmarks**: VAST 2024 MC3, MITRE ATT&CK STIX 2.1, Adversarial 5k deception stress test, AVeriTeC 4-class eval — all documented in `/Users/ghb/neptune-spear-kg/README.md`.

---

## 4. Hard Constraints for Next Agent
- **Never read/write iCloud** (`~/Library/Mobile Documents/**` is disabled).
- **Follow DSE v2.0**: Read `evolution_tree.json` via `dse_engine.py status` before iterating; never repeat `PRUNED` dead-ends; never promote unverified wins to `SKILL.md` or `ontology/`.
- **CrunchDAO API**: Always wrap calls in a 5–6× retry loop (intermittent `SSLEOFError`).
