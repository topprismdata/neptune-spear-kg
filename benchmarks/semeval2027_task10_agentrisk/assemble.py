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


def load(tag: str, split: str):
    from llm_agentrisk import load_done_ckpt
    return load_done_ckpt(HERE / f"results/llm_agentrisk_ds-flash_effort-{tag}_{split}.json")


def assemble_records(v2: dict, fs9: dict, hi: dict, drv: dict):
    """Assemble 4 checkpoints with strict validation:
    - all four id sets must match (no silent sample shrinking)
    - every severity voter must be a valid 1..5 number (no None median TypeError)
    """
    sets = [set(x) for x in (v2, fs9, hi, drv)]
    common = set.intersection(*sets)
    union = set.union(*sets)
    if common != union:
        missing = sorted(union - common)
        raise ValueError(f"input id sets differ: {len(missing)} ids missing from at least one voter (e.g. {missing[:5]})")

    out = []
    for i in sorted(common):
        gold = v2[i]["gold"]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "train"], default="dev")
    args = ap.parse_args()

    v2 = load("default_pv2", args.split)
    fs9 = load("default_fs9", args.split)
    hi = load("high_fs9", args.split)
    drv = load("default_drv", args.split)
    print(f"[assemble] n={len(v2)}")
    out = assemble_records(v2, fs9, hi, drv)

    mae = sum(abs(r["pred"]["sev"] - r["gold"]["sev"]) for r in out) / len(out)
    ja = sum(jac(r["gold"]["domains"], r["pred"]["domains"]) for r in out) / len(out)
    jb = sum(jac(r["gold"]["drivers"], r["pred"]["drivers"]) for r in out) / len(out)
    report = {"split": args.split, "n": len(out), "ST1_mae": round(mae, 4),
              "ST2a_mean_jaccard": round(ja, 4), "ST2b_mean_jaccard": round(jb, 4)}
    (HERE / f"results/ensemble_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    (HERE / f"results/ensemble_{args.split}_scores.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print("=== ASSEMBLED ===", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
