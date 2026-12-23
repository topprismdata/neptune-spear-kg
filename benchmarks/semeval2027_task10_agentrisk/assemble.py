#!/usr/bin/env python3
"""AgentRisk per-subtask assembly: combines LLM prompt variants into one system.

Inputs (results/, produced by llm_agentrisk.py / llm_agentrisk_fs.py):
  pv2  = zero-shot v2 rubric prompt, default effort
  fs9  = 9-shot + label-discipline, default effort
  v4   = 9-shot minus Auth-vs-Scope bullet, default effort  (unused in best config)
  fs9hi= same as fs9, reasoning effort=high                 (file: effort-high_fs9)

Best config found on dev (143), 2026-12-23:
  ST1 (severity)  : per-item MEDIAN of {pv2, fs9, fs9hi}      -> MAE 0.1818
  ST2a (domains)  : labels predicted by >=2 of {pv2, fs9, fs9hi}, fallback fs9 -> Jaccard 0.8823
  ST2b (drivers)  : labels predicted by >=2 of {pv2, fs9, fs9hi}, fallback fs9hi -> Jaccard 0.7821

Caveat: the vote threshold/fallback were selected on dev, so dev numbers are
mildly optimistic for the ensemble family; the official test period (1/10-1/31)
is the real measure.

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
    return {r["id"]: r for r in json.loads((HERE / f"results/llm_agentrisk_ds-flash_effort-{tag}_{split}.json").read_text())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "train"], default="dev")
    args = ap.parse_args()

    v2 = load("default_pv2", args.split)
    fs9 = load("default_fs9", args.split)
    hi = load("high_fs9", args.split)
    ids = sorted(set(v2) & set(fs9) & set(hi))
    print(f"[assemble] n={len(ids)}")

    out = []
    for i in ids:
        gold = v2[i]["gold"]
        sevs = [v2[i]["pred"]["sev"], fs9[i]["pred"]["sev"], hi[i]["pred"]["sev"]]
        sev = int(round(statistics.median(sevs)))
        preds = {}
        for key, fb in (("domains", fs9), ("drivers", hi)):
            sets = [set(r[i]["pred"][key]) for r in (v2, fs9, hi)]
            lab = [x for x, n in Counter(x for st in sets for x in st).items() if n >= 2]
            if not lab:
                lab = sorted(sets[1]) if fb is fs9 else sorted(sets[2])
            preds[key] = lab if len(lab) <= 2 else lab[:2]
        out.append({"id": i, "gold": gold,
                    "pred": {"sev": sev, "domains": preds["domains"], "drivers": preds["drivers"]},
                    "components": {"sevs": sevs}})

    mae = sum(abs(r["pred"]["sev"] - r["gold"]["sev"]) for r in out) / len(out)
    ja = sum(jac(r["gold"]["domains"], r["pred"]["domains"]) for r in out) / len(out)
    jb = sum(jac(r["gold"]["drivers"], r["pred"]["drivers"]) for r in out) / len(out)
    report = {"split": args.split, "n": len(out), "ST1_mae": round(mae, 4),
              "ST2a_mean_jaccard": round(ja, 4), "ST2b_mean_jaccard": round(jb, 4)}
    (HERE / f"results/ensemble_{args.split}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"results/ensemble_{args.split}_scores.json").write_text(json.dumps(report, indent=1))
    print("=== ASSEMBLED ===", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
