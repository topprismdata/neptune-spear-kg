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
| 2026-12-27 | laptop | DataCrunch #2 (round 52) | v2.1 (sub #21) | ❌ run **156814** `completed with errors` (27s, exit 1) | frozen requirements pinned `torch==2.13.0`, cloud constraint `torch<2.11` → pip ResolutionImpossible |
| 2026-12-28 | laptop | DataCrunch #2 (round 52) | **v2.1** (`0.50/0.25/0.25`, raw features) | pending — run **156815** (`aws-cpu`) created 2026-12-27 23:20 UTC | submission **#22** repushed with `--no-pip-freeze` (torch unpinned); 10/day quota 2 used |

## Ready to submit (NOT yet burned)

| competition | tag | evidence | submit from |
|---|---|---|---|
(none pending — DataCrunch v2.1 pushed as submission **#21** on 2026-12-27 22:30 UTC, run **156814** scoring)

> ForecastBench `2026-12-06` round: no submission record in repo/HANDOFF (only the `2026-12-06-llm.json` validator fixture); if it was actually submitted, add the line with channel/score.
