#!/usr/bin/env python3
"""Tests for CheckThat! 2027 metric implementations (task 2 + task 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ct27_metrics import (  # noqa: E402
    FRAMES,
    task2_scores,
    task4_binary_framing_f1,
    task4_multilabel_scores,
)


def test_task4_perfect_predictions():
    gold = [["Primacy"], ["Urgency", "Recency"], [], ["Skeptical"]]
    assert task4_binary_framing_f1(gold, gold) == 1.0
    s = task4_multilabel_scores(gold, gold)
    assert s["micro_f1"] == 1.0
    # macro: only the 4 used frames score 1.0; the 4 unseen frames score 0.0 -> 0.5
    assert s["macro_f1"] == 0.5

    # A fully-covering perfect run: macro is 1.0
    gold_full = [[f] for f in FRAMES]
    s2 = task4_multilabel_scores(gold_full, gold_full)
    assert s2["macro_f1"] == 1.0 and s2["micro_f1"] == 1.0


def test_task4_binary_and_partial():
    gold = [["Primacy"], [], ["Urgency"], ["Recency", "Nostalgia"]]
    pred = [["Primacy"], ["Urgency"], [], ["Recency"]]
    # binary: TP=2 (s1,s4), FP=1 (s2), FN=1 (s3) -> 2*2/(4+1+1)=0.6667
    assert abs(task4_binary_framing_f1(gold, pred) - 4 / 6) < 1e-6
    # micro: TP=2 (Primacy s1, Recency s4), FP=1 (Urgency s2), FN=2 (Urgency s3, Nostalgia s4)
    s = task4_multilabel_scores(gold, pred)
    assert abs(s["micro_f1"] - (2 * 2 / (2 * 2 + 1 + 2))) < 1e-6
    # per-label: Primacy 1.0 (TP=1), Recency 1.0 (TP=1), Urgency 0 (TP=0,FP=1,FN=1),
    #            Nostalgia 0 (flag absent), others 0 -> macro = 2/8 = 0.25
    assert abs(s["macro_f1"] - 0.25) < 1e-6


def test_task4_empty_inputs_and_string_labels():
    # string input accepted for gold/pred lists
    assert task4_binary_framing_f1(["Primacy"], ["Primacy"]) == 1.0
    # empty predictions: F1 0.0
    assert task4_binary_framing_f1(["Primacy"], [[]]) == 0.0
    # no labels anywhere -> 0.0, no crash
    assert task4_binary_framing_f1([[], []], [[], []]) == 0.0


def test_task2_macro_f1_mae_mse():
    gold = ["Low", "Mixed", "High", "High"]
    pred = ["Mixed", "Mixed", "High", "Low"]
    s = task2_scores(gold, pred, "factuality")
    # per-class: Low TP0 FP1 FN1 -> 0; Mixed TP1 FP1 FN0 -> 2/(2+1+0)=0.6667? wait FN=0,TN=0,FP=1 -> F1=2/3
    # High TP1 FP0 FN1 -> 2/3 ; macro = (0 + 2/3 + 2/3)/3 = 4/9
    assert abs(s["macro_f1"] - 4 / 9) < 1e-6
    # ordinal errors: |0-1|=1, |1-1|=0, |2-2|=0, |2-0|=2 -> MAE=3/4, MSE=(1+0+0+4)/4
    assert abs(s["mae"] - 0.75) < 1e-6
    assert abs(s["mse"] - 1.25) < 1e-6


def test_task2_bias_classes():
    gold = ["Left", "Least Biased", "Right"]
    pred = ["Left-Center", "Least Biased", "Right"]
    s = task2_scores(gold, pred, "bias")
    # single error Left(0)->Left-Center(1): MAE=1/3, MSE=1/3
    assert abs(s["mae"] - 1 / 3) < 1e-6
    assert abs(s["mse"] - 1 / 3) < 1e-6


def test_task2_validation_errors():
    try:
        task2_scores(["Low"], ["Bogus"], "factuality")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown label")
    try:
        task4_multilabel_scores([["Bogus"]], [["Primacy"]])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown frame")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
