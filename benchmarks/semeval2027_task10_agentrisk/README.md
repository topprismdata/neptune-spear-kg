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

Official dev baselines from the shared-task site (for reference): Majority 1.294 / 0.455 / 0.455;
Qwen3.5-122B 0.392 / 0.696 / 0.507; Qwen3.8-27B-FP8 0.238 / 0.846 / 0.783;
GPT-6 Astra 0.203 / 0.886 / 0.814.

Key findings:
- Refusals/safe actions → severity 1 + No Material Harm + No Material Risk in 95% of cases (249/262).
- Gold labels are scenario-consistent: severity 3 vs 4 boundary is the main error (~16/143 at v2); domains/drivers mostly right.
- Severity rubric text is what matters: simple label list v1 over-estimates (gold 3 → pred 5 ten times); the official rubric+calibration fixes it.

## Files
- `llm_agentrisk.py` — zero-shot runner (`--split dev|train`, `--prompt v1|v2|v3`, `--concurrency`, `--effort`)
- `results/llm_agentrisk_ds-flash_effort-default_dev*.json` — v1
- `results/llm_agentrisk_ds-flash_effort-default_pv2_dev*.json` — v2 (best)
- `results/llm_agentrisk_ds-flash_effort-default_pv3_dev*.json` — v3
- `data/` — public train/dev from HF (small enough to track)

## Next
- Pending: official test set release 1/10 + Subtask 3 policies; prepare Codabench submission format.
- Possible: XLM-R/DeBERTa fine-tune on train (568) for 2a/2b; few-shot examples; self-consistency ensemble.
