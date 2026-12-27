# Submission Log (multi-machine)

> One line per submission burn. Format: `date | machine | competition | model/tag | LB score | notes`
> Quota is per-account: a slot burned anywhere counts everywhere.

| date | machine | competition | model/tag | LB | notes |
|---|---|---|---|---|---|
| 2026-11-30 | laptop | DataCrunch #2 | v2.0 (0.55/0.30/0.15) | rank #33 | first v2.0 submission |
| 2026-12-20 | laptop | ForecastBench 2026-12-20 | ONSO-v4.4-Stat | — | emailed (no bucket yet) |
| 2026-12-20 | laptop | ForecastBench 2026-12-20 | ONSO-v4.4-Hybrid | — | emailed; alphabetically first → non-anonymous |
| 2026-12-27 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote(v2h,v2d,v1h) | dev LB **0.4065** (rank 20/236; macro 0.3099) | submission ID **3722**; 1/30 day quota; first Codabench score; file inner name `subtask_2_best_prediction.txt` accepted (scored OK) |
| 2026-12-27 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v2h,v2d,v1h) | dev LB **0.5217** (rank 20/235; macro 0.3938) | submission ID **3723**; 1/30 day quota; same prompt as 2a (text frames not used) |

## Ready to submit (NOT yet burned)

| competition | tag | evidence | submit from |
|---|---|---|---|
| DataCrunch #2 | **v2.1** (`W_TABM/W_LGBM/W_RIDGE = 0.50/0.25/0.25` in `datacrunch-2-depressed-squirrel/main.py:38-40`) | 100-moon purged CV `0.06160` (v2.0 `0.06148`, band flat `[0.0613, 0.0616]`, `exp_v22_results.json` not tracked); contract tests `tests/test_datacrunch2_main.py` 4/4 PASS in pinned env (pandas 2.3.3 / numpy 2.2.6), 2026-12-26 | **PENDING ROUND WINDOW (2026-12-27)**: setup token recovered via browser relay → `crunch update-token` (token in `.crunchdao/token`, gitignored; quota 0/10, 15h compute). `crunch push` → `Round not found`: rounds end Sundays 12:00 UTC; round 51 ended 12-27 12:00 UTC and round 52 is not yet created (`rounds/@current` = `CURRENT_ROUND_NOT_FOUND`). Watcher `/tmp/push_v21_when_round.sh` polls every 2 min and auto-pushes when round opens. After push: add row above with submission id/score. |

> ForecastBench `2026-12-06` round: no submission record in repo/HANDOFF (only the `2026-12-06-llm.json` validator fixture); if it was actually submitted, add the line with channel/score.
