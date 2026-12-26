# FEATURE_MAP

Route by entry point; do not scan the tree.

| Module | Entry | Data contract | Acceptance |
|---|---|---|---|
| ONSO KG (ontology + viewer) | `scripts/build_viewer.py` → `viewer/graph.html` + `exports/*` + `exports/build_manifest.json` | `ontology/onso_schema.json` + `data/meta.json` + `data/phase1..6.json` | `python scripts/build_viewer.py` → `150 nodes, 205 edges` + synced exports; `python tests/test_onso_v4.py` (12/12) |
| ONSO exports | `scripts/export_standards.py` (`generate_exports` / `verify_build_consistency`) | same `data/` | `python tests/test_onso_v4.py::test_07` + `::test_10` (regen/drift/consistency) |
| ONSO engine | `scripts/algo_engine.py` | pure functions over nodes/edges | `python tests/test_onso_v4.py` |
| DataCrunch #2 engine | `benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/main.py` (`train`/`infer`) | `Feature_*` cols, `moon`, `id`, `target` | `python tests/test_datacrunch2_main.py` (4/4) |
| DataCrunch CV experiments | `benchmarks/datacrunch2/exp_v*.py` | local parquet in `datacrunch-2-depressed-squirrel/data/` (gitignored, re-download) | not runnable without data |
| DataCrunch ledger | `benchmarks/datacrunch2/evolution_tree.json` | DSE v2.0 schema | `tests/test_repo_hygiene.py` |
| CrunchDAO SB (SBO/ONSO v5+) | `benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/main.py` | CrunchDAO stream format | `python benchmarks/crunchdao_sb/test_sbo_v50.py` (8/8) |
| ForecastBench submitter | `benchmarks/forecastbench/submit_forecastbench_v44.py` | `benchmarks/forecastbench/submissions/*.json` + `raw/questions_*.json` | `python tests/test_forecastbench_submitter.py` (3/3) |
| Metaculus / Manifold bots | `benchmarks/metaculus/onso_metaculus_bot.py`, `benchmarks/manifold/onso_manifold_paper_trader.py` | API + `.env` keys | manual / live |
| Repo hygiene gate | `tests/test_repo_hygiene.py` | git index + repo files (incl. tracked-doc PII email scan) | `python tests/test_repo_hygiene.py` (6/6) |
| KG boundary validator | `scripts/build_viewer.py` `validate_kg_boundary` | `data/phase*.json` vs `ontology/onso_schema.json` enums | negative cases inside `tests/test_onso_v4.py` `test_01` (subtype/stage/discipline/status/granularity/admiralty/network_side/bool-confidence) |
| AgentRisk submission pack | `benchmarks/semeval2027_task10_agentrisk/submission_pack.py` + `policy/policy_illustrative_v1.json` (policy = input data, engine reads rules from file; **policy.md checked `12-26`: F3 = global-priority semantics, status VERIFIED_OFFICIAL_POLICY_MD**; official kit tracked at `starting_kit/st12ab/`) | `results/ensemble_<split>.json` (pred side) | `test_submission_pack.py` (27, incl. subprocess CLI gates); day-0 ST1/2a/2b: `make_submission.py` → ONE combined predictions.jsonl zip (official format; **official evaluate.py parity verified bit-exact on dev**); day-0 S3: `make --task s3 ...` (--against hard-required; s3 --policy required, no dev default) |
| Dark-net projection | `scripts/algo_engine.py` `analyze_dark_network_projection` | membership = `network_side: "adversary"` node attribute (data-declared, no hardcoded IDs); comm subgraph = explicit relay predicates | `tests/test_onso_v4.py` `test_04`, `test_12` |
| SemEval27 Task9 ST1 data+metrics | `benchmarks/semeval2027_task9/ct9_data.py` (`load_annotations`, `load_lang_annotations`, `parse_participant`, `recover_offsets`, `load_test_paragraphs`), `ct9_metrics.py` | final annotations + 400 subtask2 jpgs are tracked (3571 files ~89MB; raw-documents/ + zips ignored, re-download via Codabench) | `python benchmarks/semeval2027_task9/test_ct9.py` (6/6); `test_task9_fixes.py` (8) |
| Task9 ST1 trainers (EN / multi / distill) | `benchmarks/semeval2027_task9/train_st1.py`, `train_st1_multi.py`, `eval_thresholds.py` (`--lang`), `train_utils.py`, `eval_artifact.py` | models in `results/xlmr_*` (gitignored; best-epoch only + `history.json`/`training_meta.json` with weights sha256); tracked: `results/dev_pseudo_BG.jsonl` + `results/threshold_sweep_multi*.log` + `train_multi_distill_run.log` + `train_multi_distill2_run.log`; **not tracked**: EN `dev_pseudo.jsonl`, `train_multi_run.log`, weights | logs `results/threshold_sweep_multi*.log`; `test_task9_fixes.py`; **eval artifacts auto-written** to `results/eval_<model>_<LANG>.json` (schema v2: sha256 bindings + semantic validation, atomic write; `[artifact] wrote …` on stdout); `test_eval_artifact.py` (12) |
| Task9 ST1 test-period prediction | `benchmarks/semeval2027_task9/predict_st1.py` (CLI), `ct9_submission.py` (`write_submission`/`validate_submission`/`frames_from_probs`/`fuse_union_hi`), `ct9_data.py` (`load_test_paragraphs`; auto-detects `given` LF / `raw` CRLF-preserving / `recover` +2-per-break offsets) | needs `training_meta.json` model dir (fails closed otherwise) + test participant file + raw-documents; official test ST1 `01-19→01-27` (tentative) | `python benchmarks/semeval2027_task9/test_st1_submission.py` (13); verified on official trial data EN/BG/PT/RU 249 paras, 0 bad slices |
| Task9 ST1 LLM scorers | `benchmarks/semeval2027_task9/llm_zeroshot.py`, `llm_fewshot.py`, `pseudo_label_dev.py`, `llm_ckpt.py` (ERROR-row-safe resume shared loader) | `.env` MiniMax key; dev offsets → text via offset-bug recovery | ckpt jsonl in `results/` (gitignored, local-only) |
| AgentRisk (Task10) prompts | `benchmarks/semeval2027_task10_agentrisk/llm_agentrisk.py` (`v1/v2/v3`, `load_done_ckpt`, `gold_of`/`score_records`), `llm_agentrisk_fs.py`, `llm_agentrisk_drv.py`, `assemble.py` (`--stage1-only` -> drv context; unlabeled test supported) | HF `AgentRisk/agentrisk-data-2027` (train 568 / dev 143; **data/ + results/ NOT tracked**) | `python benchmarks/semeval2027_task10_agentrisk/test_assemble.py` (22, mocked E2E incl. test split; `assemble --backend` selects checkpoint family); dev replicated from scratch via `run_dev_via_omp.py` (omp CLI backend, `omp-flash` tag): ST1 0.1818 (=hist), 2a 0.8741 (hist 0.8823), 2b 0.7855 (hist 0.7949); historical API-run artifacts themselves remain UNVERIFIED_HISTORICAL_RESULT (not tracked); assembled system in HANDOFF §1 |
| CheckThat27 metrics (framing F1) | `benchmarks/checkthat2027/ct27_metrics.py` | Task2 ordinal + Task4 8-frame | `pytest benchmarks/checkthat2027/test_ct27_metrics.py` (6 passed) |

## Full verification

```bash
python scripts/build_viewer.py            # rebuilds viewer + exports + build_manifest.json
python tests/test_onso_v4.py              # 12/12 (exports drift + build determinism + manifest partial-state + data-declared adversary membership & source-grade pins)
python tests/test_repo_hygiene.py         # 6/6
python benchmarks/semeval2027_task9/test_ct9.py      # 6/6
python benchmarks/semeval2027_task9/test_task9_fixes.py  # 8 (venv for llm_fewshot import check)
python benchmarks/semeval2027_task9/test_st1_submission.py  # 13 (test-split loader + submission writer/validator + predict CLI)
python benchmarks/semeval2027_task10_agentrisk/test_assemble.py  # 22
python benchmarks/semeval2027_task10_agentrisk/test_test_round.py  # 23 (pre-flight gates T01-T03/T05)
python tests/test_datacrunch2_main.py     # 4/4 under pinned pandas==2.3.3 (pandas 3.x: read-only view bug, see risk)
python tests/test_forecastbench_submitter.py
python benchmarks/crunchdao_sb/test_sbo_v50.py
pytest benchmarks/checkthat2027/test_ct27_metrics.py  # 6 passed
```

## Reproducibility gaps (2026-12-25 audit, B04 — NOT_VERIFIED)

The following artifacts are NOT in git; a fresh clone cannot reproduce the stated historical numbers (marked `UNVERIFIED_HISTORICAL_RESULT`):
- Task9: `results/dev_pseudo.jsonl` (EN 417 rows), `train_multi_run.log`, all `results/xlmr_*` model weights (train_multi_distill_run.log and train_multi_distill2_run.log ARE tracked — they support 0.4500 / 0.4526; `results/dev_pseudo_BG.jsonl` is tracked).
- Task9 BG threshold claim (`t=0.40 -> 0.3808`) withdrawn; no BG evaluation artifact exists.
- Task10: `data/` (HF public, re-downloadable) and `results/` (all dev checkpoints + assembled scores) untracked.
- DataCrunch: `benchmarks/datacrunch2/results/exp_v22_results.json` ignored by `.gitignore` (`results/`).
- Historical Task9 weights (`xlmr_multi`, `xlmr_multi_distill`) predate the best-epoch fix and are last-epoch weights; their "best epoch" metrics do not correspond to the saved weights.
- ACH/DST evidence filter (B05) status split: engineering unification RESOLVED (shared `claim_evidence_edges`); numerical stability RESOLVED; **evidence-independence certification NOT_VERIFIED** (role-based heuristic, not an independence proof).
- TTL count units: `566` = generated Turtle text lines (`render_rdf_turtle` return); `~2800` = rdflib-parsed triples (different unit, not a count change; export line count unchanged by fixes).
