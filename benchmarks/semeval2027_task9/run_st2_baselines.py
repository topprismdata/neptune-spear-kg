#!/usr/bin/env python3
"""Subtask 2 (Framing in Images) baselines on a doc-level split of the EN train set.

Runs without GPU. Prints micro/macro F1 (official scorer semantics: empty
prediction list -> "None" class).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ct2_data import FRAMES14, load_st2_train, split_by_doc
from ct2_metrics import micro_macro_f1

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "full-data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA))
    ap.add_argument("--lang", default="EN")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None, help="write JSON report here")
    args = ap.parse_args()

    rows = load_st2_train(args.lang, args.data_root)
    train, val = split_by_doc(rows, val_frac=args.val_frac, seed=args.seed)
    print(f"{args.lang} rows={len(rows)} train={len(train)} val={len(val)}")

    freq = Counter(f for r in train for f in r["frames"])
    n_none = sum(1 for r in val if not r["frames"])
    print(f"val None rate = {n_none / len(val):.3f}")
    print("top train frames:", freq.most_common(5))

    gold = [list(r["frames"]) for r in val]
    preds = {}

    preds["all_none"] = [[] for _ in val]
    preds["oracle"] = [list(g) for g in gold]

    top1 = freq.most_common(1)[0][0]
    preds[f"always_{top1}"] = [[top1] for _ in val]

    # prevalence threshold chosen on TRAIN only
    for th in (0.05, 0.10, 0.15, 0.20):
        keep = [f for f, c in freq.items() if c / len(train) >= th]
        preds[f"freq_ge_{int(th * 100)}pct"] = [list(keep) for _ in val]

    report = {}
    for name, p in preds.items():
        m = micro_macro_f1(p, gold)
        report[name] = {"micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"]}
        print(f"{name:24s} micro={m['micro_f1']:.4f} macro={m['macro_f1']:.4f}")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "lang": args.lang, "n_train": len(train), "n_val": len(val),
            "val_none_rate": n_none / len(val),
            "baselines": report,
        }, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
