# CUDA Node Runbook (neptune-spear-kg)

> **For**: the CUDA Linux box (cloned this repo). Coordinator = macOS laptop (`HANDOFF.md` is the single source of truth — read it first).
> **Discipline**: this repo is now MULTI-MACHINE. Two rules keep it sane:
> 1. **One writer per benchmark at a time** — see role table below. Before touching a shared file, `git pull`; after finishing, `git push`.
> 2. **Submission quota is per-ACCOUNT, not per-machine** — a Kaggle/CrunchDAO/FB slot burned from either machine counts the same. Log every submission in `SUBMISSIONS.md` (append one line: date, competition, model tag, LB score if known).

## 0. Bootstrap (first hour on the CUDA box)

```bash
cd neptune-spear-kg
# Python env (repo is tested on 3.10; use the same)
pyenv install -s 3.10.14 && pyenv local 3.10.14
python -m venv .venv && source .venv/bin/activate
pip install -U pip wheel
# Core stack (versions pinned in use: torch cu121+, lightgbm, catboost, sklearn, scipy, pandas, pyarrow)
pip install "torch" --index-url https://download.pytorch.org/whl/cu124
pip install numpy pandas pyarrow scikit-learn scipy lightgbm catboost joblib kaggle requests pytest
# CrunchDAO CLI (SB real-time + DataCrunch)
pip install crunchdao
# secrets — NEVER commit; the laptop's .env is gitignored on purpose
cp .env.example .env 2>/dev/null || touch .env
#   then paste keys from your password manager: ONSO_LLM_API_KEY, ONSO_LLM_BASE_URL,
#   ONSO_FORECAST_MODEL, MANIFOLD_API_KEY (same values as laptop .env)
nvidia-smi   # confirm CUDA >= 12.x visible
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Data bootstrap (data/ is gitignored by design):

```bash
# CrunchDAO SB: via crunch CLI (account token in .env or crunch config)
crunch --help   # then download the SB dataset per hub.crunchdao.com instructions
# DataCrunch #2: parquet lives in data/ (gitignored) — re-download from the competition page
#   target path used by main.py: benchmarks/datacrunch2/data/ (check main.py DATA path)
# ForecastBench: nothing local — official qset auto-downloads on round day
# Metaculus / Manifold: pure API, no local data
```

Verify the engine before anything else:

```bash
python -m pytest tests/ -q          # 7 tests: datacrunch2 engine + FB submitter + onso_v4
python benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/main.py --help 2>/dev/null || head -40 benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/main.py
```

## 1. Role partition (avoid double-burn)

| Workstream | Owner | Why |
|---|---|---|
| **DataCrunch experiments (v2.2+: multi-seed TabM bags K=24-48, PLR/periodic embeddings, 3rd/4th pillar)** | **CUDA** | GPU accelerates TabM/U-Shape training 10-50×; this is HANDOFF iteration #2/#3 which awaited compute |
| **CrunchDAO SB real-time** (SBO v5.0) | **CUDA trains, laptop submits** | GPU retrain heavier models; submission slots stay single-writer |
| **ForecastBench biweekly rounds** | Laptop (coordinator) | LLM calls are API-bound, not GPU-bound; keep one submitter |
| **Metaculus / Manifold** | Laptop | API-bound, tiny |
| **New GPU competitions** (see §3) | **CUDA** | The whole point of this node |
| Ledger (evolution trees, HANDOFF) | Laptop merges | CUDA writes experiment reports under `benchmarks/<comp>/results/` and pushes; laptop folds into ledger |

## 2. First CUDA jobs (in order of expected value)

```bash
# J1 — DataCrunch v2.2: re-run exp_v22 100m CV with 3-seed TabM bag (HANDOFF §2 item 3)
#   copy exp_v22_100moon_purged_cv.py -> exp_v23_seedbag_cv.py, set TABM_SEEDS=(3,) or bag wider;
#   gate: mean IC must beat 0.06160 by >0.002 else PRUNE (pre-registered discipline)
# J2 — DataCrunch v2.2b: PLR/periodic per-feature embeddings (HANDOFF §2 item 2, TabM ICLR 2025)
# J3 — Kaggle GPU competition bootstrap (pick from the shortlist agreed in session; put code
#   under benchmarks/<new-comp>/ following the existing layout conventions)
```

Experiment discipline (same as laptop): pre-register the gate BEFORE running; log node + verdict via
`benchmarks/datacrunch2/../dse_engine.py` (if script supports it) or a one-line entry in the experiment log;
a failed gate PRUNES the branch — no re-running with tweaked gates.

## 3. Hardware note

Batch sizes/VRAM in existing scripts assume Apple MPS (16GB unified). On CUDA:
- keep `device = cuda`, but re-tune batch size upward (x2-x4) and watch VRAM
- `_IS_CUDA` in datacrunch2 main.py refers to CUDA for LightGBM — on Linux+CUDA it will use GPU LightGBM; if the build lacks GPU LightGBM, set `n_jobs=-1` (CPU) and keep Torch on GPU
- torch index: match driver (cu124 assumed; downgrade to cu121 if driver is older)

## 4. Sync protocol

```bash
git pull --rebase origin main   # before starting a session
git push                        # after any artifact worth keeping (results json, logs, notes)
```

`HANDOFF.md` edits: CUDA adds entries only under a `### CUDA node` subsection at the top; the laptop
integrates them into the main body. Never rewrite another machine's section.
