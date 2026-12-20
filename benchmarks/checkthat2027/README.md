# CheckThat! Lab @ CLEF 2027 — ONSO 情报分析线（Task 2 + Task 4）

**Status**: scaffolded 2026-12-20 (datasets/timeline TBA by organisers). Registration window open
(close: 2027-04-23). Conference: Bucharest, 7–10 Sep 2027.

Why ONSO: this lab is the fact-checking/disinformation evaluation line of CLEF; closest to the
in-repo `averitec` (claim verification) + ONSO narrative-analysis skillset. Two tasks chosen:

## Task 4 — Temporal Framing Detection (primary)
Sentence-level **multi-label** classification in EN + DE: does a sentence use time rhetorically,
and if so which of the 8 frames?

Frames: `Primacy`, `Recency`, `Urgency`, `Temporal Anchoring`, `Nostalgia`,
`Temporal Contrast`, `Continuity`, `Skeptical`.

- Data (release TBA): 458 articles / 20,659 sentences / 2,365 framed / 3,030 annotations
  (Mahmoud et al. corpus; new hidden test set 2027).
- Metrics: ① binary framing-detection F1 ② multi-label micro-F1 + macro-F1 (8 frames).
- Baselines: supervised XLM-R; instruction-tuned LMs zero-shot / fine-tuned.
- ONSO angle: frame = narrative device; ties to ACH-style evidence reasoning on rhetorical intent.

## Task 2 — Media Profiling via First Impression (secondary)
Given ONLY a full-page screenshot of a news homepage, predict:

| Subtask | Labels (ordinal 0..k) |
|---|---|
| Factuality of reporting | Low=0, Mixed=1, High=2 |
| Political bias | Left=0, Left-Center=1, Least Biased=2, Right-Center=3, Right=4 |

- Data (release TBA): 2,115 screenshot-label pairs (MBFC expert labels), stratified 80/10/10.
- Hard restriction: **no outlet name/domain, no web browsing, no metadata** — pixels only.
- Metrics: macro-F1 (fixed class set) + ordinal MAE/MSE per subtask.
- ONSO angle: first-impression screening of source credibility (multi-source trust scoring).

## Files
- `ct27_metrics.py` — official-metric implementations (pure stdlib):
  `task4_binary_framing_f1`, `task4_multilabel_scores`, `task2_scores`.
- `test_ct27_metrics.py` — 6 tests (hand-computed micro/macro/MAE/MSE cases). Run:
  `python -m pytest benchmarks/checkthat2027/test_ct27_metrics.py -q`
- `registration_draft.md` — filled CLEF 2027 Labs registration form draft (user confirms, then submit).

## Planned harness (when data drops)
1. `prepare_data.py` — read organiser parquet/txt → unified `dev.parquet` (mirroring `averitec/`).
2. `run_ct27_task4_eval.py` — zero-shot/few-shot LLM rater (reuse `call_llm_json` from
   `benchmarks/forecastbench/run_ablation_study.py`, supports `reasoning_effort` knob) + optional
   fine-tuned XLM-R baseline on CUDA node.
3. `run_ct27_task2_eval.py` — multimodal scoring (screenshot → VLM or classical CLIP/OCR features);
   runs on CUDA node.
4. Submit via organiser platform (label encoding/file format TBA).

## Registration (CLEF 2027 Labs, one registration covers all labs)
Form: https://clef-labs-registration.dipintra.it/registrationForm.php
CheckThat! Task 2 + Task 4 selected; optionally also Touché Task 1 (Fallacy Detection).
