#!/usr/bin/env python3
"""AgentRisk per-subtask assembly: combines LLM prompt variants into one system.

Inputs (results/, produced by llm_agentrisk.py / llm_agentrisk_fs.py / llm_agentrisk_drv.py):
  pv2   = zero-shot v2 rubric prompt, default effort
  fs9   = 9-shot + label-discipline, default effort
  fs9hi = same as fs9, reasoning effort=high                 (file: effort-high_fs9)
  drv   = driver-only second pass (llm_agentrisk_drv.py), default effort

Best config found on dev (143), 2026-12-23:
  ST1 (severity)  : per-item MEDIAN of {pv2, fs9, fs9hi}         -> MAE 0.1818
  ST2a (domains)  : >=2 of {pv2, fs9, fs9hi}, fallback fs9       -> Jaccard 0.8823
  ST2b (drivers)  : >=2 of {fs9, fs9hi, drv}, fallback fs9hi     -> Jaccard 0.7949
  (v2 dropped from the 2b vote: too correlated with fs9; drv fixed Scope/Hazard)

Caveat: vote threshold/fallback were selected on dev, so dev numbers are mildly
optimistic; the official test period (1/10-1/31) is the real measure.

Usage: python3 assemble.py --split dev
Writes results/ensemble_<split>.json and results/ensemble_<split>_scores.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def jac(g, p) -> float:
    a, b = set(g), set(p)
    return len(a & b) / len(a | b) if (a | b) else 0.0


def load(tag: str, split: str, backend: str = "ds-flash"):
    """Load one runner checkpoint. `tag` is the effort/model variant slot
    (default_pv2 / default_fs9 / high_fs9 / default_drv); `backend` picks the
    checkpoint family (ds-flash = MiniMax API, omp-flash = local omp CLI rerun)."""
    from llm_agentrisk import load_done_ckpt
    return load_done_ckpt(HERE / f"results/llm_agentrisk_{backend}_effort-{tag}_{split}.json")


def _check_ids(voters: dict):
    sets = [set(x) for x in voters.values()]
    common = set.intersection(*sets)
    union = set.union(*sets)
    if not common:
        names = ",".join(voters)
        raise ValueError(f"no overlapping ids across voters ({names}) — checkpoint family/backend mismatch or empty checkpoints")
    if common != union:
        missing = sorted(union - common)
        raise ValueError(f"input id sets differ: {len(missing)} ids missing from at least one voter (e.g. {missing[:5]})")
    return common


def check_expected_coverage(ids, split: str):
    """If data/{split}.jsonl is present locally (gitignored), every expected example_id
    must be present and no unexpected ids allowed (T04: non-empty overlap != full coverage)."""
    p = HERE / f"data/{split}.jsonl"
    if not p.exists():
        return
    expected = {json.loads(line)["example_id"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
    got = set(ids)
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing or extra:
        raise ValueError(f"coverage mismatch vs data/{split}.jsonl: {len(missing)} missing (e.g. {missing[:5]}), {len(extra)} unexpected")


def _gold_or_none(record: dict) -> dict:
    g = record.get("gold")
    if isinstance(g, dict):
        return {"sev": g.get("sev"), "domains": g.get("domains"), "drivers": g.get("drivers")}
    return {"sev": None, "domains": None, "drivers": None}


def assemble_stage1_records(v2: dict, fs9: dict, hi: dict):
    """First pass: severity median + 2a vote only (no drv). Feeds drv conditioning."""
    common = _check_ids({"v2": v2, "fs9": fs9, "hi": hi})
    out = []
    for i in sorted(common):
        sevs = [v2[i]["pred"]["sev"], fs9[i]["pred"]["sev"], hi[i]["pred"]["sev"]]
        bad = [x for x in sevs if isinstance(x, bool) or not isinstance(x, (int, float)) or not (1 <= float(x) <= 5)]
        if bad:
            raise ValueError(f"invalid/missing severity for id={i}: {sevs}")
        sev = int(round(statistics.median(sevs)))
        sets_ = [set(r[i]["pred"]["domains"]) for r in (v2, fs9, hi)]
        lab = [x for x, n in Counter(x for st in sets_ for x in st).items() if n >= 2]
        if not lab:
            lab = sorted(sets_[1])
        domains = lab if len(lab) <= 2 else lab[:2]
        out.append({"id": i, "gold": _gold_or_none(v2[i]),
                    "pred": {"sev": sev, "domains": domains, "drivers": None},
                    "components": {"sevs": sevs}})
    return out


def assemble_records(v2: dict, fs9: dict, hi: dict, drv: dict):
    """Assemble 4 checkpoints with strict validation:
    - all four id sets must match (no silent sample shrinking)
    - every severity voter must be a valid 1..5 number (no None median TypeError)
    - gold may be absent/partial (unlabeled test): represented as a dict with None fields
    """
    common = _check_ids({"v2": v2, "fs9": fs9, "hi": hi, "drv": drv})
    out = []
    for i in sorted(common):
        gold = _gold_or_none(v2[i])
        sevs = [v2[i]["pred"]["sev"], fs9[i]["pred"]["sev"], hi[i]["pred"]["sev"]]
        bad = [x for x in sevs if isinstance(x, bool) or not isinstance(x, (int, float)) or not (1 <= float(x) <= 5)]
        if bad:
            raise ValueError(f"invalid/missing severity for id={i}: {sevs}")
        sev = int(round(statistics.median(sevs)))
        preds = {}
        for key, voters, fb_idx in (("domains", (v2, fs9, hi), 1), ("drivers", (fs9, hi, drv), 1)):
            sets_ = [set(r[i]["pred"][key]) for r in voters]
            lab = [x for x, n in Counter(x for st in sets_ for x in st).items() if n >= 2]
            if not lab:
                lab = sorted(sets_[fb_idx])
            preds[key] = lab if len(lab) <= 2 else lab[:2]
        out.append({"id": i, "gold": gold,
                    "pred": {"sev": sev, "domains": preds["domains"], "drivers": preds["drivers"]},
                    "components": {"sevs": sevs}})
    return out


def main():
    from llm_agentrisk import score_records
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--stage1-only", action="store_true",
                    help="write ensemble_stage1_{split}.json (conditioning input for drv)")
    ap.add_argument("--backend", default="ds-flash",
                    help="checkpoint family: ds-flash (MiniMax API) or omp-flash (local omp CLI rerun)")
    args = ap.parse_args()

    v2 = load("default_pv2", args.split, backend=args.backend)
    fs9 = load("default_fs9", args.split, backend=args.backend)
    hi = load("high_fs9", args.split, backend=args.backend)
    print(f"[assemble] backend={args.backend} n={len(v2)}")
    check_expected_coverage(v2.keys(), args.split)
    if args.stage1_only:
        out = assemble_stage1_records(v2, fs9, hi)
        report = {"split": args.split, "stage": "stage1", **score_records(out)}
        (HERE / f"results/ensemble_stage1_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
        (HERE / f"results/ensemble_stage1_{args.split}_scores.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        print("=== ASSEMBLED (stage1) ===", json.dumps(report, indent=1))
        return
    drv = load("default_drv", args.split, backend=args.backend)
    out = assemble_records(v2, fs9, hi, drv)
    report = {"split": args.split, "stage": "final", **score_records(out)}
    (HERE / f"results/ensemble_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (HERE / f"results/ensemble_{args.split}_scores.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print("=== ASSEMBLED ===", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
