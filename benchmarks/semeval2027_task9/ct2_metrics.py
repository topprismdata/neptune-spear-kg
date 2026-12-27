#!/usr/bin/env python3
"""SemEval 2027 Task 9 - Subtask 2 (Framing in Images) official metrics.

Mirrors the official scorer (starter-kit-v2/subtask2a_2b/scorer-subtask-2.py):
  * an empty frame list maps to the explicit "None" class;
  * classes = 14 frames + "None";
  * primary = micro-F1, complementary = macro-F1 (zero_division=1: a class with
    no gold and no prediction contributes 1.0 to the macro average).
"""
from __future__ import annotations

from ct2_data import FRAMES14, NONE

CLASSES = list(FRAMES14) + [NONE]


def _as_set(frames) -> set[str]:
    s = {f for f in frames if f}
    return s if s else {NONE}


def counts(preds, golds, classes=CLASSES) -> dict[str, dict[str, int]]:
    """Per-class TP/FP/FN over the binarized (classes) representation."""
    st = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    for p, g in zip(preds, golds):
        ps, gs = _as_set(p), _as_set(g)
        for c in classes:
            pin, gin = c in ps, c in gs
            if pin and gin:
                st[c]["tp"] += 1
            elif pin:
                st[c]["fp"] += 1
            elif gin:
                st[c]["fn"] += 1
    return st


def _f1(tp: int, fp: int, fn: int, zero_division: float = 1.0) -> float:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return zero_division
    return 2 * tp / denom


def micro_macro_f1(preds, golds, classes=CLASSES) -> dict:
    """Return micro/macro F1 plus per-class F1 (official scorer semantics)."""
    st = counts(preds, golds, classes)
    tp = sum(v["tp"] for v in st.values())
    fp = sum(v["fp"] for v in st.values())
    fn = sum(v["fn"] for v in st.values())
    per_class = {c: _f1(v["tp"], v["fp"], v["fn"]) for c, v in st.items()}
    return {
        "micro_f1": _f1(tp, fp, fn, 0.0),
        "macro_f1": sum(per_class.values()) / len(per_class),
        "per_class": per_class,
        "counts": st,
    }
