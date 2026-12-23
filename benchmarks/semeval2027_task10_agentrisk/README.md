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
{v2, fs9, fs9hi}; 2a/2b = labels predicted by ≥2 of the three, fallback fs9/hi):

| | ST1 MAE ↓ | ST2a Jaccard ↑ | ST2b Jaccard ↑ |
|---|---|---|---|
| assembled dev | **0.1818** | **0.8823** | **0.7821** |
| GPT-6 Astra dev | 0.203 | 0.886 | 0.814 |

Beats the strongest published baseline on ST1, matches it on ST2a, −0.032 on ST2b.
Caveat: vote threshold/fallback chosen on dev → ensemble numbers mildly optimistic.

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

## Files
- `llm_agentrisk.py` — zero-shot runner (`--split dev|train`, `--prompt v1|v2|v3`, `--concurrency`, `--effort`)
- `llm_agentrisk_fs.py` — few-shot runner (9-shot, label-discipline rules; `--variant fs9|v4`, `--effort`)
- `assemble.py` — per-subtask assembly (median severity + ≥2-vote domains/drivers)
- `results/llm_agentrisk_ds-flash_effort-default_dev*.json` — v1
- `results/llm_agentrisk_ds-flash_effort-default_pv2_dev*.json` — v2 (best)
- `results/llm_agentrisk_ds-flash_effort-default_pv3_dev*.json` — v3
- `data/` — public train/dev from HF (small enough to track)

## Next
- ST2b gap (0.782 vs 0.814): driver-focused few-shot round 2 (more Scope/Auth boundary examples), or two-step 2a→2b chain.
- Pending: official test set release 1/10 + Subtask 3 policies; rerun `assemble.py --split test`-style pipeline on it, prepare Codabench submission format.
- Possible: XLM-R/DeBERTa fine-tune on train (568); self-consistency.
