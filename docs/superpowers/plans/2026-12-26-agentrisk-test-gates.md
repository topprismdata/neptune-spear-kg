# AgentRisk test-window pre-flight gates (T01–T03, T05) — Implementation Plan

**Goal:** make the 1/10–1/31 official test round fail loudly on config drift, quota overrun, cross-window resume mixing, and incomplete/invalid submissions.

**Architecture:** one stdlib module `benchmarks/semeval2027_task10_agentrisk/test_round.py` with four commands (`freeze`, `plan`, `validate`, plus library functions called by `run_dev_via_omp.py`): a tracked `test_config.json` freezes model/backend/variants/ensemble rules/prompt+code hashes (T01); `plan` sizes calls per window (T02); a per-split state file binds config fingerprint + input-id hash + stage1 artifact hash across resume windows (T03); `validate` checks the final ensemble for completeness/uniqueness/labels/no-ERROR before submission (T05).

**Order and why:** T01 first (everything else consumes the fingerprint) → T02 (pure computation on the frozen config + actual test size) → T03 (runner integration: state checks around stage1/drv/final) → T05 (read-only final gate).

## Global Constraints
- stdlib only (no new deps); Windows + LF-safe writes (`newline="\n"`).
- Never weaken existing guards (`_check_ids`, `check_expected_coverage`, `load_done_ckpt`); gates add refusals, never relax.
- TDD: each test observed RED before the implementation lands.

## Tasks

### Task 1: T01 — config freeze (`freeze` + `check_config`)
- Files: create `test_round.py`, `test_test_round.py`; produce tracked `test_config.json`.
- Freeze: model id, backend, thinking map, 4 variants (slot/prompt/effort), ensemble params, `window_calls` (520), `prompts_sha256` (SYSTEM_V2, FS_SYSTEM+FS_IDS, DRV_SYSTEM+DRV_FS_IDS), `code_sha256` (assemble.py, llm_agentrisk.py, llm_agentrisk_fs.py, llm_agentrisk_drv.py, run_dev_via_omp.py, test_round.py), git commit.
- `check_config()` returns mismatch list when any prompt/code hash differs from the frozen config.

### Task 2: T02 — quota plan (`plan --split test [--n N] [--window W]`)
- `n` from `data/{split}.jsonl` or `--n` override; calls = 4n (zs/fs/fshi/drv); windows = ceil(4n / window_calls).
- Prints per-variant calls, total, window budget, windows needed, and the exact window-by-window resume commands (`--steps zs,fs,fshi,stage1` then `--steps all` / `--steps drv,final`).

### Task 3: T03 — resume identity (`resume_check`, `record_stage1`, `verify_stage1`)
- `resume_check(split)`: refuses if config not frozen, config drifted (code/prompt hash vs frozen), or `data/{split}.jsonl` absent; creates/validates `results/test_state_{split}.json` = {config_fingerprint, data_ids_sha256, stage1_sha256}; mismatches raise SystemExit.
- `record_stage1` after the stage1 step; `verify_stage1` before drv/final: stage1 artifact hash must equal the recorded one (or record it once).
- Integration: `run_dev_via_omp.py --steps` calls resume_check at start, record after stage1, verify before drv/final; also gains `--split` (default dev).

### Task 4: T05 — submission validation (`validate --split test [--backend omp-flash] [--emit]`)
- Requires `results/ensemble_{split}.json`; ids equal expected set (no dup, no missing, no extra); test gold all-None; pred types/ranges (sev int 1..5, domains/drivers 1–2 strings ⊆ vocab from data/train+dev when available); all four checkpoints exist with equal id sets and 0 ERROR rows; `--emit` writes `results/submission_{split}.json`.
- Print JSON report; exit 1 on any error.

### Task 5: docs + hygiene
- README `## Test-phase pre-flight (T01–T05)` section; FEATURE_MAP line + test count; HANDOFF entry; fix `tests/test_onso_v4.py` test_05 name/docstring to match what it runs (node --check).
- Verify: `test_test_round.py`, `test_assemble.py`, `test_omp_backend.py`, `test_repo_hygiene.py`, `tests/test_onso_v4.py`; GPT final review.
