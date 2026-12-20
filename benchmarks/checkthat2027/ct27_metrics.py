#!/usr/bin/env python3
"""Official-metric implementations for CheckThat! Lab @ CLEF 2027 tasks.

Task 4 (Temporal Framing Detection): sentence-level multi-label, EN+DE.
  - Binary framing detection: F1 for framed vs non-framed sentences.
  - Multi-label frame classification: micro-F1 and macro-F1 across 8 frames.
    Labels: Primacy, Recency, Urgency, Temporal Anchoring, Nostalgia,
            Temporal Contrast, Continuity, Skeptical

Task 2 (Media Profiling via First Impression): screenshot-only.
  - Factuality of reporting: Low=0, Mixed=1, High=2  -> macro-F1, MAE, MSE
  - Political bias: Left=0, Left-Center=1, Least Biased=2, Right-Center=3, Right=4
    -> macro-F1, MAE, MSE

Pure-Python (stdlib only) so the harness runs anywhere. Verified by test_ct27_metrics.py.
"""

from __future__ import annotations

from typing import Iterable, Sequence

# ---------------------------------------------------------------- Task 4 ----
FRAMES = (
    "Primacy",
    "Recency",
    "Urgency",
    "Temporal Anchoring",
    "Nostalgia",
    "Temporal Contrast",
    "Continuity",
    "Skeptical",
)

# ---------------------------------------------------------------- Task 2 ----
FACTUALITY_CLASSES = ("Low", "Mixed", "High")
FACTUALITY_ORDINAL = {name: i for i, name in enumerate(FACTUALITY_CLASSES)}

BIAS_CLASSES = ("Left", "Left-Center", "Least Biased", "Right-Center", "Right")
BIAS_ORDINAL = {name: i for i, name in enumerate(BIAS_CLASSES)}


def _norm_frames(labels: Iterable[str] | None) -> set[str]:
    """Normalise a gold/predicted frame list (accepts lists, sets, comma-joined strings)."""
    if labels is None:
        return set()
    if isinstance(labels, str):
        labels = [s.strip() for s in labels.split(",") if s.strip()]
    return {str(x).strip() for x in labels if str(x).strip()}


def _binary_f1(tp: int, fp: int, fn: int) -> float:
    """F1 for the positive class, defined as 0.0 when there is nothing to get right."""
    if 2 * tp + fp + fn == 0:
        return 0.0
    return 2.0 * tp / (2.0 * tp + fp + fn)


def task4_binary_framing_f1(gold: Sequence[Iterable[str] | None],
                            pred: Sequence[Iterable[str] | None]) -> float:
    """Collapse the eight frames into a single framing decision and score its F1.

    Positive class = sentence contains at least one temporal frame.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        g_has, p_has = bool(_norm_frames(g)), bool(_norm_frames(p))
        if g_has and p_has:
            tp += 1
        elif p_has and not g_has:
            fp += 1
        elif g_has and not p_has:
            fn += 1
    return _binary_f1(tp, fp, fn)


def _label_counts(golds: Sequence[set[str]], preds: Sequence[set[str]],
                  label: str) -> tuple[int, int, int]:
    tp = sum(1 for g, p in zip(golds, preds) if label in g and label in p)
    fp = sum(1 for g, p in zip(golds, preds) if label not in g and label in p)
    fn = sum(1 for g, p in zip(golds, preds) if label in g and label not in p)
    return tp, fp, fn


def task4_multilabel_scores(gold: Sequence[Iterable[str] | None],
                            pred: Sequence[Iterable[str] | None]) -> dict:
    """Micro-F1 and Macro-F1 across the eight temporal frames (multi-label).

    micro-F1 = 2*TP_total / (2*TP_total + FP_total + FN_total) over all (sentence, label) pairs.
    macro-F1 = mean of per-label F1 over the fixed eight-frame taxonomy; a label with no
               true positives and no predicted positives scores 0.0 (unscorable -> 0), which
               matches the strict checkthat evaluation convention.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    golds = [_norm_frames(g) for g in gold]
    preds = [_norm_frames(p) for p in pred]
    unknown = {lab for g in golds + preds for lab in g} - set(FRAMES)
    if unknown:
        raise ValueError(f"unknown frame label(s): {sorted(unknown)}")

    per_label = {}
    tp_t = fp_t = fn_t = 0
    for label in FRAMES:
        tp, fp, fn = _label_counts(golds, preds, label)
        tp_t += tp
        fp_t += fp
        fn_t += fn
        per_label[label] = round(_binary_f1(tp, fp, fn), 6)

    micro = _binary_f1(tp_t, fp_t, fn_t)
    macro = sum(per_label.values()) / len(FRAMES)
    return {
        "micro_f1": round(micro, 6),
        "macro_f1": round(macro, 6),
        "per_label_f1": per_label,
    }


# ---------------------------------------------------------------- Task 2 ----
def _macro_f1_from_confusion(gold_idx: Sequence[int], pred_idx: Sequence[int],
                             n_classes: int) -> float:
    """Macro-F1 over the FIXED label set 0..n_classes-1 (absent classes contribute 0)."""
    f1s = []
    for c in range(n_classes):
        tp = sum(1 for g, p in zip(gold_idx, pred_idx) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold_idx, pred_idx) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold_idx, pred_idx) if g == c and p != c)
        f1s.append(_binary_f1(tp, fp, fn))
    return sum(f1s) / n_classes


def _ordinal_errors(gold_idx: Sequence[int], pred_idx: Sequence[int]) -> tuple[float, float]:
    n = len(gold_idx)
    if n == 0:
        return 0.0, 0.0
    diffs = [abs(g - p) for g, p in zip(gold_idx, pred_idx)]
    mae = sum(diffs) / n
    mse = sum(d * d for d in diffs) / n
    return mae, mse


def task2_scores(gold: Sequence[str], pred: Sequence[str], target: str) -> dict:
    """Score one subtask of CheckThat! 2027 Task 2.

    target: 'factuality' (Low/Mixed/High) or 'bias' (Left..Right).
    Returns macro-F1 (fixed class set) + ordinal MAE + MSE.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    if target == "factuality":
        classes, ordinal = FACTUALITY_CLASSES, FACTUALITY_ORDINAL
    elif target == "bias":
        classes, ordinal = BIAS_CLASSES, BIAS_ORDINAL
    else:
        raise ValueError("target must be 'factuality' or 'bias'")

    bad = {str(x) for x in list(gold) + list(pred)} - set(classes)
    if bad:
        raise ValueError(f"unknown label(s) for {target}: {sorted(bad)}")

    gold_idx = [ordinal[x] for x in gold]
    pred_idx = [ordinal[x] for x in pred]
    macro = _macro_f1_from_confusion(gold_idx, pred_idx, len(classes))
    mae, mse = _ordinal_errors(gold_idx, pred_idx)
    return {
        "macro_f1": round(macro, 6),
        "mae": round(mae, 6),
        "mse": round(mse, 6),
    }
