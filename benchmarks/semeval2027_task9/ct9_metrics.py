#!/usr/bin/env python3
"""SemEval 2027 Task 9 Subtask-1 metrics: paragraph-level multi-label.

Primary metric: Micro-F1 over all (paragraph, frame) predictions (standard for
paragraph-level multi-label frame detection). Secondary: Macro-F1 (per-frame),
and Exact-Set-Match as a diagnostic.
"""
from __future__ import annotations

from collections import defaultdict

FrameSet = frozenset[str]


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def multilabel_scores(gold: list[FrameSet], pred: list[FrameSet]) -> dict:
    """Compute micro-F1, macro-F1, exact-set-match, per-frame stats."""
    if len(gold) != len(pred):
        raise ValueError(f"length mismatch: {len(gold)} vs {len(pred)}")
    tp = fp = fn = 0
    per_frame: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # frame -> tp,fp,fn
    exact = 0
    for g, p in zip(gold, pred):
        if g == p:
            exact += 1
        for f in g & p:
            tp += 1
            per_frame[f][0] += 1
        for f in p - g:
            fp += 1
            per_frame[f][1] += 1
        for f in g - p:
            fn += 1
            per_frame[f][2] += 1
    micro_p, micro_r, micro_f = prf(tp, fp, fn)
    f1s = {}
    for f, (t, fpf, fnf) in sorted(per_frame.items()):
        _, _, f1 = prf(t, fpf, fnf)
        f1s[f] = f1
    macro_f = sum(f1s.values()) / len(f1s) if f1s else 0.0
    return {
        "micro_f1": micro_f,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "macro_f1": macro_f,
        "exact_set_match": exact / len(gold) if gold else 0.0,
        "per_frame_f1": f1s,
        "tp_fp_fn": {"tp": tp, "fp": fp, "fn": fn},
    }


def format_report(scores: dict, title: str = "Task 9 ST1 scores") -> str:
    lines = [f"=== {title} ===",
             f"Micro-F1  {scores['micro_f1']:.4f}  (P={scores['micro_precision']:.4f} R={scores['micro_recall']:.4f})",
             f"Macro-F1  {scores['macro_f1']:.4f}",
             f"Exact-set-match  {scores['exact_set_match']:.4f}",
             "Per-frame F1:"]
    for f, f1 in sorted(scores["per_frame_f1"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {f:<46} {f1:.3f}")
    return "\n".join(lines)
