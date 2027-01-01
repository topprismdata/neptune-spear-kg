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
| 2026-12-28 | laptop | DataCrunch #2 (round 52) | **v2.1** (`0.50/0.25/0.25`, raw features) | run **156815** completed successfully, **Score 0.0267**, selected for OOS | submission **#22** repushed with `--no-pip-freeze` (torch unpinned); 10/day quota 2 used |
| 2026-12-28 | laptop | AgentRisk S1 (Codabench comp 18508, dev) | ensemble `median{v2,fs9,fs9hi}` | dev LB **0.181818** (MAE) | submissions **1202086 / 1202087** (double-tap) Finished; matches local dev 0.1818 exactly |
| 2026-12-28 | laptop | AgentRisk S2a (Codabench comp 18509, dev) | ensemble `vote≥2{v2,fs9,fs9hi}` | dev LB **0.882284** (Jaccard) | submission **1202097** Finished; matches local dev 0.8823 |
| 2026-12-29 | laptop | AgentRisk S2b (Codabench comp 18510, dev) | ensemble `vote≥2{fs9,fs9hi,drv}` | dev LB **0.794872** (Jaccard) | submission **1205311** Finished after ~55 min default-queue wait; matches local dev 0.7949 |
| 2026-12-29 | laptop | AgentRisk S3 (Codabench comp 18674, dev) | policy engine over S1/2a/2b ensemble (`policy_illustrative_v1`) | dev LB **0.808960** (Macro-F1) | submissions **1205451 / 1205455** Finished (~40 min default-queue wait); 143 rows; illustrative policy scored well against official dev labels |
| 2026-12-31 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote(v1h,v2d,v2h) + few-shot v3fs fill for 8 moderated images | dev LB **0.4839** (macro 0.3651) | submission **4502** via Codabench HTTP API; few-shot prompt got 0/55 422 (was 8/55); old 0.4065 (sub 3722) superseded |
| 2026-12-31 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | 4-voter vote≥2 {v1h,v2d,v2h,fsh} | dev LB **0.4320** (macro 0.3351) | submission **4505** — REJECTED (worse than vote3+fill 0.4839: few-shot is useful only as fill for moderated images) |
| 2026-12-31 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v1h,v2d,v2h) + few-shot v3fs fill for 2 moderated images | dev LB **0.6087** (macro 0.4605) | submission **4504** via Codabench HTTP API; few-shot prompt got 0/20 422 (was 2/20); old 0.5217 (sub 3723) superseded |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote(v1h,v2d,v2h) + v4c fill (5-shot image-only examples) | dev LB **0.4960** (macro 0.4326) | submission **4507** — new best (prev 4502 0.4839) |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote(v1h,v2d,v4c) + v4c fill | dev LB **0.4921** (macro 0.4327) | submission **4508** |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM v4c alone | dev LB **0.4275** (macro 0.3880) | submission **4509** |
| 2027-01-01 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v2d, v2tc, v4ctc) + v2tc fill (text-ctx prompts) | dev LB **0.6364** (macro 0.5883) | submission **4511** — new best (prev 4504 0.6087) |
| 2027-01-01 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v1h,v2d,v2h) + v2tc fill | dev LB **0.5957** (macro 0.4605) | submission **4512** |
| 2027-01-01 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM v2tc alone (zero-shot v2 + text-ctx) | dev LB **0.5909** (macro 0.5957) | submission **4513** |
| 2027-01-01 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v2h, v4ctc) + v2tc fill | dev LB **0.5000** (macro 0.5111) | submission **4510** |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM union(v2d, predicted-counts text-ctx, v4c) | dev LB **0.3974** (macro 0.3696) | submission **4532** — predicted text-ctx (ST1 d3 model → frame counts); union over-predicts |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM v2h + predicted-counts text-ctx alone | dev LB **0.4553** (macro 0.3805) | submission **4533** |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote3 + predicted-counts fill | dev LB **0.4640** (macro 0.4117) | submission **4534** — worse than 4507 vote3+v4c fill 0.4960 |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (Codabench comp 8, dev) | VLM vote(v1h,v2d,v2h) — 8 formerly-422 images re-queried OK, no fill | dev LB **0.4480** (macro 0.3336) | submission **4535** — driver rehearsal (run_st2_all_test.sh); worse than 4507 0.4960 → 2a best stays 4507 (vote3 + v4c fill) |
| 2027-01-01 | laptop | SemEval Task 9 ST2b EN (Codabench comp 12, dev) | VLM vote(v2d,v2tc,v4ctc) + v2tc fill — 2 formerly-422 images re-queried OK | dev LB **0.6512** (macro 0.5883) | submission **4536** — **new 2b best** (prev 4511 0.6364); driver rehearsal |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (Codabench comp 4, dev) | XLM-R d3 multi-distill (t=0.50), **official ST1 format** | dev LB **0.4235** (macro 0.3871; rank 51/~100) | submission **4540** — first ST1 dev submission; **found & fixed a format bug**: official scorer reads frames as separate TAB columns over ALL paragraphs (NONE = empty frame cell, offsets = participant-given); our generator had `+`-joined frames + omitted NONE rows (would have failed on test day). Fix in `submit_st1_test.py` + `validate_st1_submission.py` + tests; verified with official `scorer-subtask-1.py` |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (Codabench comp 4, dev) | union fusion LLM zero-shot ∪ XLM-R d3@0.50 | dev LB **0.4170** (macro 0.3716) | submission **4541** — **fusion worse than single on dev (−0.0065)**, opposite of val (+0.012) → EN test-day: single XLM-R (dev-scored better); fusion kept as optional |
| 2027-01-01 | laptop | SemEval Task 9 ST1 BG (Codabench comp 3, dev) | XLM-R d3 multi-distill (t=0.55), official ST1 format | dev LB **0.5457** (macro 0.4654; rank 22/29) | submission **4543** |
| 2027-01-01 | laptop | SemEval Task 9 ST1 PT (Codabench comp 5, dev) | XLM-R d3 multi-distill (t=0.55), official ST1 format | dev LB **0.5947** (macro 0.4631; rank 28/29) | submission **4544** |
| 2027-01-01 | laptop | SemEval Task 9 ST1 RU (Codabench comp 6, dev) | XLM-R d3 multi-distill (t=0.55), official ST1 format | dev LB **0.6002** (macro 0.5373; rank 19/21) | submission **4545** |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (Codabench comp 4, dev) | XLM-R d3 multi-distill (t=0.50) re-submit | dev LB **0.4235** (macro 0.3871) | submission **4546** — re-submitted to put the best back on the LB (Codabench keeps only the team's LAST submission: 4541 fusion had replaced 4540) |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (comp 4, dev) | LLM zero-shot only (DeepSeek-Flash, 558 paras) | dev LB **0.4004** (macro 0.3252) | submission **4547** — diagnostic: LLM-only < XLM-R single (0.4235) and < fusion (0.4170) on dev → union drags on dev (LLM precision lower); LB overwritten by 4547 |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (comp 4, dev) | XLM-R d3 (t=0.50) re-submit | dev LB **0.4235** | submission **4548** — restored best on LB after 4547 |
| 2027-01-01 | laptop | SemEval Task 9 ST2a EN (comp 8, dev) | vote3 + v4c fill (re-submit of 4507) | dev LB **0.4960** (macro 0.4326) | submission **4549** — restored the 2a best on the LB (4535 rehearsal 0.4480 had replaced 4507) |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (comp 4, dev) | XLM-R **3-model ensemble** {multi, multi_distill, multi_distill3} @t=0.45 | dev LB **0.4327** (macro 0.4010) | submission **4566** — **new best** (prev 4548 0.4235); val 0.4094 vs 0.3911 single |
| 2027-01-01 | laptop | SemEval Task 9 ST1 BG (comp 3, dev) | XLM-R 2-model ensemble {multi, multi_distill3} @t=0.55 | dev LB 0.5154 (macro 0.4337) | submission **4567** — REJECTED (belows single 0.5457; val +0.007 did not transfer) → restored by 4568 |
| 2027-01-01 | laptop | SemEval Task 9 ST1 BG (comp 3, dev) | XLM-R d3 single (re-submit of 4543) | dev LB **0.5457** (macro 0.4654) | submission **4568** — restored BG best |
| 2027-01-01 | laptop | SemEval Task 9 ST1 PT (comp 5, dev) | XLM-R **3-model ensemble** {multi, multi_distill2, multi_distill3} @t=0.60 | dev LB **0.6038** (macro 0.4782) | submission **4569** — **new best** (prev 4544 0.5947) |
| 2027-01-01 | laptop | SemEval Task 9 ST1 RU (comp 6, dev) | XLM-R **3-model ensemble** {multi_distill, multi_distill2, multi_distill3} @t=0.55 | dev LB **0.6061** (macro 0.5467) | submission **4570** — **new best** (prev 4545 0.6002) |
| 2027-01-01 | laptop | SemEval Task 9 ST1 PT (comp 5, dev) | XLM-R ens3 {multi, multi_distill2, multi_distill3}@0.60 **∪ LLM zero-shot (670 dev paras)** | dev LB **0.6550** (macro 0.5570) | submission **4571** — **new best** (prev 4569 0.6038, **+0.051**); val union 0.6652 |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (comp 4, dev) | XLM-R ens3 @0.45 **∪ LLM zero-shot** | dev LB 0.4210 (macro 0.3803) | submission **4572** — REJECTED (worse than ens3 0.4327) → restored by 4573 |
| 2027-01-01 | laptop | SemEval Task 9 ST1 EN (comp 4, dev) | XLM-R ens3 (re-submit of 4566) | dev LB **0.4327** (macro 0.4010) | submission **4573** — restored EN best (union does NOT transfer for EN) |
| 2027-01-01 | laptop | SemEval Task 9 ST1 RU (comp 6, dev) | XLM-R ens3 {multi_distill, multi_distill2, multi_distill3}@0.55 **∪ LLM zero-shot 584 paras** | dev LB **0.6348** (macro 0.5776) | submission **4574** — **new best** (prev 4570 0.6061, **+0.029**); val union 0.6650 |

## Ready to submit (NOT yet burned)

| competition | tag | evidence | submit from |
|---|---|---|---|
(none pending — DataCrunch v2.1 pushed as submission **#21** on 2026-12-27 22:30 UTC, run **156814** scoring)

> ForecastBench `2026-12-06` round: no submission record in repo/HANDOFF (only the `2026-12-06-llm.json` validator fixture); if it was actually submitted, add the line with channel/score.
>
> **ForecastBench registration APPROVED 2026-12-31** (FRI email): team `ONSO-Research`; anonymous name `Anonymous 221`; bucket folder `https://console.cloud.google.com/storage/browser/forecastbench-submissions-prod-submissions/cd9f5ed6/binary/2027-01-03`; next round **2027-01-03** (00:00 UTC question set, due 23:59:59 UTC); ≤3 sets/round with ≤1 public. Bucket permission verified 2026-12-31 23:54 UTC+8 with a test upload `ONSO-Research_test_upload.txt` via browser relay GCS console. The 2026-12-06 and 2026-12-20 email sets were **not accepted** (team was unregistered at the time).
