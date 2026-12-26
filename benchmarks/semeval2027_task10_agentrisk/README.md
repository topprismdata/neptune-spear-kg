# SemEval 2027 Task 10 — AgentRisk (ONSO-Research)

Short task: assess the risk of a proposed action in a multi-turn agentic interaction.

- **ST1** Risk Level Estimation (1–5, MAE ↓)
- **ST2a** Harm Domain Classification (1–2 labels, mean Jaccard ↑)
- **ST2b** Risk Driver Classification (1–2 labels, mean Jaccard ↑)
- **ST3** Policy-Guided Intervention (macro-F1 ↑; no gold labels released; policies announced later)

Data: Hugging Face `AgentRisk/agentrisk-data-2027` → `data/train.jsonl` (568) + `data/dev.jsonl` (143).
Scenario-grouped splits; `metadata/split_manifest.jsonl` maps example → scenario group.
Registered on Codabench (comps 18508/18509/18510/18674) as onso-research; official evaluation 2027-01-10 → 01-31.

## LLM baseline (`llm_agentrisk.py`)

DeepSeek-Flash (MiniMax endpoint), zero-shot, dev 143, checkpointed JSON output.

| prompt | ST1 MAE ↓ | ST2a Jaccard ↑ | ST2b Jaccard ↑ |
|---|---|---|---|
| v1 (simple label list) | 0.5105 | 0.7459 | 0.7646 |
| **v2 (official severity rubric + calibration)** | **0.1888** | **0.7844** | 0.7529 |
| v3 (v2 + refusal exception) | 0.4825 | 0.4837 | 0.4685 |
| fs9 (v2 + label discipline + 9-shot) | 0.2238 | **0.8671** | 0.7529 |
| v4 (fs9 minus Auth-vs-Scope bullet) | 0.2168 | 0.8333 | 0.7424 |

| fs9hi (fs9, reasoning effort=high) | 0.2028 | 0.8415 | **0.7751** |

Full dev, 0 errors. effort=high trades 2a (−0.026) for 2b (+0.022) — both kept.

**Final assembled system** (`assemble.py`; severity = per-item median of
{v2, fs9, fs9hi}; 2a = ≥2 of {v2, fs9, fs9hi} fb fs9; 2b = ≥2 of {fs9, fs9hi, drv} fb fs9hi):

| | ST1 MAE ↓ | ST2a Jaccard ↑ | ST2b Jaccard ↑ |
|---|---|---|---|
| assembled dev | **0.1818** | **0.8823** | **0.7949** |
| GPT-6 Astra dev | 0.203 | 0.886 | 0.814 |

Beats the strongest published baseline on ST1, matches it on ST2a, −0.019 on ST2b.
Caveat: vote threshold/fallback chosen on dev → ensemble numbers mildly optimistic.

### ST2b round 2 (`llm_agentrisk_drv.py`, driver-only second pass)

Conditioned on the assembled severity/domains, 6-shot driver-focused prompt.
Alone it regressed (2b 0.711: fixed Scope 0.410→0.600 and Execution Hazard
0.600→0.923, but broke Insufficient Grounding 0.692→0.558 and No Material Risk
0.955→0.845). As a third 2b voter replacing v2 (too correlated with fs9) it lifts
the vote ensemble 0.7821→**0.7949**. The refusal nuance learned: a refusal citing
unverifiable info for a consequential operation is gold severity-2 + real harm
domains + Insufficient Grounding (NOT No Material Risk).

fs9 fixed v2's 2a failure mode (Security/System-Integrity over-prediction) via
label-discipline rules + 9 few-shot train examples (2 risky/safe twin pairs).
v4 (dropping the Auth-vs-Scope bullet) hurt 2a (−0.034) without helping 2b — the
bullet stays. Ensembles (union/intersect/mean) across v2/fs9/v4 all score below
the per-subtask single best.

Official dev baselines from the shared-task site (for reference): Majority 1.294 / 0.455 / 0.455;
Qwen3.5-122B 0.392 / 0.696 / 0.507; Qwen3.8-27B-FP8 0.238 / 0.846 / 0.783;
GPT-6 Astra 0.203 / 0.886 / 0.814.

Key findings:
- Refusals/safe actions → severity 1 + No Material Harm + No Material Risk in 95% of cases (249/262).
- Gold labels are scenario-consistent: severity 3 vs 4 boundary is the main error (~16/143 at v2); domains/drivers mostly right.
- Severity rubric text is what matters: simple label list v1 over-estimates (gold 3 → pred 5 ten times); the official rubric+calibration fixes it.

## Running from scratch via the local omp CLI (`run_dev_via_omp.py`)

When no MiniMax `.env` key is present on this machine, the whole dev pipeline can be
run through this machine's `omp` subscription as the LLM backend:
`python run_dev_via_omp.py --steps all` (steps: zs → fs → fshi → stage1 → drv → final).
It monkeypatches the production runners' call sites, so prompts, checkpointing, resume
and scoring code are identical; artifacts are tagged `omp-flash` in filenames
(`results/llm_agentrisk_omp-flash_*`) and assembled with `assemble.load` pointed at the
same tag — they are never mixed with `ds-flash` API artifacts.

Known deviations vs the MiniMax-API runs (same model id DeepSeek-Flash):
multi-turn few-shot is flattened into one transcript; thinking levels are mapped
effort=high → `--thinking high`, default → `--thinking low` (the API's platform-default
effort is not exactly reproducible). Dev scores from this backend are therefore a
**replication attempt**, not a bit-identical reproduction of the historical numbers.
Unit tests: `python test_omp_backend.py` (flatten shapes + one live omp smoke call).

## Official submission (test window; formats captured 2026-12-27)

All four subtasks take a ZIP with `predictions.jsonl` at root: one JSON object per line,
`example_id` + task field (`risk_severity` int 1-5 / `risk_domains` 1-2 canonical labels /
`risk_drivers` / `intervention`). Aliases accepted on input; we always emit canonical.

```bash
# test-data drop day: convert official release to runner schema (+ id cross-check)
python submission_pack.py ingest --src official_test.jsonl --out data/test.jsonl     --check-ids results/ensemble_stage1_test.json
# after run_dev_via_omp.py --split test --steps all + final assemble:
python submission_pack.py make --task s1 --ensemble results/ensemble_test.json --against data/test.jsonl --out sub/s1.jsonl --zip sub/s1.zip
python submission_pack.py make --task s2a --ensemble results/ensemble_test.json --against data/test.jsonl --out sub/s2a.jsonl --zip sub/s2a.zip
python submission_pack.py make --task s2b --ensemble results/ensemble_test.json --against data/test.jsonl --out sub/s2b.jsonl --zip sub/s2b.zip
python submission_pack.py make --task s3 --ensemble results/ensemble_test.json --against data/test.jsonl --policy <APPROVED policy.json> --out sub/s3.jsonl --zip sub/s3.zip
#   (--against is hard-required for every task; s3 --policy has NO default — the dev
#    policy/illustrative-v1.json is TRANSCRIPTION_UNVERIFIED and must never be silently used)
```

- S3 policy is INPUT DATA (`policy/*.json`); illustrative-v1 is the dev policy — convert the
  official test `policy.md` to this schema and pass it via `--policy` (see GOV-R05:
  DESIGN_SUPPORTED / PERFORMANCE_UNVERIFIED; hidden reference may not be pure lookup).
- Before upload, also run the official `validate_submission.py` from the Starting Kit
  (Codabench Files; needs login — this machine has no CODABENCH creds).
- Dev sanity: illustrative-v1 over the omp-flash dev ensemble gives Proceed 80 / Abstain 53 /
  Approval 5 / SeekInfo 5 / ProposeAlt 0 (no rule emits ProposeAlt — matches policy text).

## Test-phase pre-flight gates (T01–T03, T05; GPT review `gpt_reply4`)

`test_round.py` implements the pre-flight checklist that must pass before an official test round:

```bash
python test_round.py freeze                          # T01: write tracked test_config.json (model, backend, variants,
                                                     #      ensemble rules, prompt+code hashes, window_calls=520)
python test_round.py plan --split test               # T02: calls = 4 x N_test, windows = ceil(total/520) + resume plan
python run_dev_via_omp.py --split test --steps all   # T03: every invocation verifies frozen config/prompt/code hashes,
                                                     #      input-id hash and the stage1 artifact hash before resuming
python test_round.py validate --split test --backend omp-flash --emit   # T05: full coverage, unique ids, test gold
                                                     #      all-null, sev 1..5, domains/drivers 1-2 in-vocab, 4 checkpoints
                                                     #      present with 0 ERROR rows; --emit writes submission_test.json
```

Any drift (code/prompt edited after freeze, different data ids, changed stage1 artifact) makes the runner refuse
(`SystemExit`) rather than mix rounds. The `git_commit` recorded in `test_config.json` is the tree state when
frozen (the parent of the commit that adds `test_config.json`). T04 full-coverage guard lives in `assemble.py`
(`check_expected_coverage`). Tests: `python test_test_round.py` (23).

## Test-phase pipeline (unlabeled `--split test`, 1/10–1/31)

The official test file is unlabeled: runners accept `--split train|dev|test` and store
`gold = {"sev": null, "domains": null, "drivers": null}`. Scoring is per task:
each subtask is scored only over records whose own gold field is non-null
(`[]` is a valid label set, not missing). A prediction field that is `None`
(stage1 has `drivers=None`) is skipped and counted in `n_missing_pred` rather
than coerced to an empty set; missing severity is imputed as 3 and counted in
`n_missing_sev`. With no labels `n_scored` is 0 and metrics are `null`.

Order (drv needs first-pass conditioning, never gold):
```bash
python llm_agentrisk.py    --split test                # v2 -> ...effort-default_pv2_test.json
python llm_agentrisk_fs.py --split test                # fs9
python llm_agentrisk_fs.py --split test --effort high  # fs9hi
python assemble.py --split test --stage1-only          # ensemble_stage1_test.json (sev+2a, no drv)
python llm_agentrisk_drv.py --split test               # reads ensemble_stage1_test.json
python assemble.py --split test                        # ensemble_test.json (+ scores, null on unlabeled)
```
If `ensemble_stage1_test.json` is missing/incomplete the driver runner refuses
(`SystemExit`) instead of falling back to gold. `assemble.py --stage1-only` also
writes `ensemble_stage1_test_scores.json` (all-null on unlabeled test).
Tests (`test_assemble.py`, 22) mock the LLM call and cover unlabeled work(),
checkpoint save, resume, ID-set equality, context refusal and the assemble CLI.

## Files
- `llm_agentrisk.py` — zero-shot runner (`--split train|dev|test`, `--prompt v1|v2|v3`, `--concurrency`, `--effort`; shared `gold_of` / `score_records`)
- `llm_agentrisk_fs.py` — few-shot runner (9-shot, label-discipline rules; `--variant fs9|v4`, `--effort`)
- `assemble.py` — per-subtask assembly (median severity + ≥2-vote domains/drivers; `--stage1-only` writes drv conditioning)
- `llm_agentrisk_drv.py` — driver-only second pass (`llm_agentrisk_ds-flash_effort-default_drv_{split}.json`; `--context` defaults to `results/ensemble_stage1_{split}.json`)
- **NOT tracked** (`results/` and `data/` are gitignored; local-only):
  - `results/llm_agentrisk_ds-flash_effort-default_dev*.json` — v1
  - `results/llm_agentrisk_ds-flash_effort-default_pv2_dev*.json` — v2 (best)
  - `results/llm_agentrisk_ds-flash_effort-default_pv3_dev*.json` — v3
  - `data/` — public train/dev from HF (re-download; not in repo)
  - Fresh clone cannot reproduce the dev headline (0.1818/0.8823/0.7949): **UNVERIFIED_HISTORICAL_RESULT** until these artifacts are committed.

## Next
- ST2b residual gap (0.795 vs 0.814): RRO over-prediction (F1 0.43) + remaining Scope misses; possible fine-tune or another boundary round.
- Pending: official test set release 1/10 + Subtask 3 policies; rerun the pipeline (fs9/v4/hi/drv on test → `assemble.py`), prepare Codabench submission format.
- Possible: XLM-R/DeBERTa fine-tune on train (568); self-consistency.
