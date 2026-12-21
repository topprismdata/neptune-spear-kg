#!/usr/bin/env python3
"""Baseline scorers for SemEval 2027 Task 9 Subtask 1 (EN).

Produces the first leaderboard-style numbers with trivial predictors:
  majority        -> predict the single most frequent frame for every paragraph
  prior-sample    -> predict per-frame marginal priors as Bernoulli draws (seeded)
  oracle          -> gold itself (sanity: must score 1.0 micro-F1)

Real models (LLM zero-shot, XLM-R fine-tune) run on the CUDA node; the harness
contract is: predict() -> list[frozenset[str]] aligned with the loader output.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ct9_data import load_annotations, load_raw_documents, resolve_true_offsets, to_multilabel  # noqa: E402
from ct9_metrics import format_report, multilabel_scores  # noqa: E402


def baseline_majority(paras) -> list[frozenset]:
    top = Counter(f for p in paras for f in p.frames).most_common(1)[0][0]
    return [frozenset({top}) for _ in paras]


def baseline_prior_sample(paras, seed: int = 7) -> list[frozenset]:
    rng = random.Random(seed)
    n = len(paras)
    marginal = Counter(f for p in paras for f in p.frames)
    none_mass = sum(1 for p in paras if not p.frames) / n
    probs = {f: c / n for f, c in marginal.items()}
    out = []
    for _ in range(n):
        labs = {f for f, p in probs.items() if rng.random() < p}
        if not labs and rng.random() > none_mass:
            labs = {max(probs, key=probs.get)}
        out.append(frozenset(labs))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/full-data/6_training-final-training-data/EN")
    ap.add_argument("--lang", default="EN")
    args = ap.parse_args()
    base = Path(args.base)
    paras = load_annotations(base / "subtask-1-annotations-with-paragraphs.txt")
    docs = load_raw_documents(base / "raw-documents")
    resolved = resolve_true_offsets(paras, docs)
    n_unresolved = sum(1 for _, s, _ in resolved if s < 0)
    gold = to_multilabel(paras)
    print(f"[{args.lang}] paragraphs={len(paras)} docs={len({p.doc for p in paras})} "
          f"unresolved_offsets={n_unresolved}")
    for name, pred in [
        ("majority", baseline_majority(paras)),
        ("prior-sample", baseline_prior_sample(paras)),
        ("oracle", gold),
    ]:
        s = multilabel_scores(gold, pred)
        print(format_report(s, f"{name}"))
        print()


if __name__ == "__main__":
    main()
