# FEATURE_MAP

Route by entry point; do not scan the tree.

| Module | Entry | Data contract | Acceptance |
|---|---|---|---|
| ONSO KG (ontology + viewer) | `scripts/build_viewer.py` → `viewer/graph.html` | `ontology/onso_schema.json` + `data/meta.json` + `data/phase1..6.json` | `python scripts/build_viewer.py` → `150 nodes, 205 edges`; `python tests/test_onso_v4.py` (7/7) |
| ONSO exports | `scripts/export_standards.py` | same `data/` | `python tests/test_onso_v4.py::test_07` |
| ONSO engine | `scripts/algo_engine.py` | pure functions over nodes/edges | `python tests/test_onso_v4.py` |
| DataCrunch #2 engine | `benchmarks/datacrunch2/datacrunch-2-depressed-squirrel/main.py` (`train`/`infer`) | `Feature_*` cols, `moon`, `id`, `target` | `python tests/test_datacrunch2_main.py` (4/4) |
| DataCrunch CV experiments | `benchmarks/datacrunch2/exp_v*.py` | local parquet in `datacrunch-2-depressed-squirrel/data/` (gitignored, re-download) | not runnable without data |
| DataCrunch ledger | `benchmarks/datacrunch2/evolution_tree.json` | DSE v2.0 schema | `tests/test_repo_hygiene.py` |
| CrunchDAO SB (SBO/ONSO v5+) | `benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44/main.py` | CrunchDAO stream format | `python benchmarks/crunchdao_sb/test_sbo_v50.py` (8/8) |
| ForecastBench submitter | `benchmarks/forecastbench/submit_forecastbench_v44.py` | `benchmarks/forecastbench/submissions/*.json` + `raw/questions_*.json` | `python tests/test_forecastbench_submitter.py` (3/3) |
| Metaculus / Manifold bots | `benchmarks/metaculus/onso_metaculus_bot.py`, `benchmarks/manifold/onso_manifold_paper_trader.py` | API + `.env` keys | manual / live |
| Repo hygiene gate | `tests/test_repo_hygiene.py` | git index + repo files | `python tests/test_repo_hygiene.py` (5/5) |
| SemEval27 Task9 ST1 data+metrics | `benchmarks/semeval2027_task9/ct9_data.py`, `ct9_metrics.py` | `data/full-data/6_training-final-training-data/{EN,BG,PT,RU}/` (gitignored, 482MB — CUDA re-download via Codabench comp 4 Files) | `python benchmarks/semeval2027_task9/test_ct9.py` (6/6, stdlib-only metrics) |
| Task9 ST1 trainers (EN / multi / distill) | `benchmarks/semeval2027_task9/train_st1.py` (`--augment-pseudo`), `train_st1_multi.py` (repeatable `--augment-pseudo`), `eval_thresholds.py` | models in `results/xlmr_*` (gitignored; logs + pseudo jsonl tracked) | logs `results/threshold_sweep_multi*.log` |
| Task9 ST1 LLM scorers | `benchmarks/semeval2027_task9/llm_zeroshot.py`, `llm_fewshot.py`, `pseudo_label_dev.py` (`--lang`, error-row-safe resume) | `.env` MiniMax key; dev offsets → text via offset-bug recovery | ckpt jsonl in `results/` |
| AgentRisk (Task10) prompts | `benchmarks/semeval2027_task10_agentrisk/llm_agentrisk.py` (`v1/v2/v3`), `llm_agentrisk_fs.py` (fs9/v4/drv), `assemble.py` | HF `AgentRisk/agentrisk-data-2027` (train 568 / dev 143) | dev scores in `results/`; assembled system in HANDOFF §5 |
| CheckThat27 metrics (framing F1) | `benchmarks/checkthat2027/ct27_metrics.py` | Task2 ordinal + Task4 8-frame | `python benchmarks/checkthat2027/test_ct27_metrics.py` (6/6) |

## Full verification

```bash
python scripts/build_viewer.py
python tests/test_onso_v4.py
python tests/test_datacrunch2_main.py
python tests/test_forecastbench_submitter.py
python benchmarks/crunchdao_sb/test_sbo_v50.py
python tests/test_repo_hygiene.py
```
