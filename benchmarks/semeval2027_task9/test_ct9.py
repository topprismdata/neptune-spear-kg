#!/usr/bin/env python3
"""Hand-computed unit tests for ct9_metrics and ct9_data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "semeval2027_task9"))

from ct9_data import Paragraph, load_annotations, to_multilabel  # noqa: E402
from ct9_metrics import multilabel_scores, prf  # noqa: E402


def test_prf_basics():
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)
    p, r, f = prf(2, 0, 2)  # perfect precision, recall 0.5, F1 = 2/3
    assert p == 1.0 and r == 0.5 and abs(f - 0.6666666666666666) < 1e-9


def test_multilabel_micro():
    gold = [frozenset({"A"}), frozenset({"A", "B"}), frozenset(), frozenset({"C"})]
    pred = [frozenset({"A"}), frozenset({"A"}), frozenset(), frozenset({"C", "A"})]
    s = multilabel_scores(gold, pred)
    # tp=3 (A,A,C), fp=1 (A on para3), fn=1 (B on para1)
    assert (s["tp_fp_fn"]["tp"], s["tp_fp_fn"]["fp"], s["tp_fp_fn"]["fn"]) == (3, 1, 1)
    assert abs(s["micro_f1"] - 0.75) < 1e-9  # P=0.75 R=0.75
    assert s["exact_set_match"] == 0.5  # para0 and para2 only


def test_multilabel_per_frame_and_macro():
    gold = [frozenset({"A"}), frozenset({"A"}), frozenset({"B"})]
    pred = [frozenset({"A"}), frozenset({"A"}), frozenset({"A"})]
    s = multilabel_scores(gold, pred)
    assert abs(s["per_frame_f1"]["A"] - 0.8) < 1e-9  # tp=2 fp=1 -> P=2/3 R=1
    assert s["per_frame_f1"]["B"] == 0.0
    assert abs(s["macro_f1"] - 0.4) < 1e-9


def test_empty_pred_and_gold():
    s = multilabel_scores([frozenset(), frozenset()], [frozenset(), frozenset()])
    assert s["micro_f1"] == 0.0  # nothing to score
    assert s["exact_set_match"] == 1.0


def test_loader_parses_none_and_multi_frame():
    import tempfile
    lines = [
        "EN_M_TRAIN_3.txt\t0\t10\tEconomic\tSome text here",
        "EN_M_TRAIN_3.txt\t10\t20\tHealth_and_safety\tCrime_and_punishment\tTwo frames text",
        "EN_D_TRAIN_4.txt\t0\t5\t-\tNo frame",
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("\n".join(lines))
        path = fh.name
    paras = load_annotations(path)
    assert len(paras) == 3
    assert paras[0].frames == ("Economic",)
    assert paras[1].frames == ("Health_and_safety", "Crime_and_punishment")
    assert paras[2].frames == ()
    labels = to_multilabel(paras)
    assert labels[1] == frozenset({"Health_and_safety", "Crime_and_punishment"})


def test_loader_rejects_unknown_frame():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("EN_M_TRAIN_3.txt\t0\t10\tNot_a_frame\ttext")
        path = fh.name
    try:
        load_annotations(path)
        assert False, "should have raised"
    except ValueError as e:
        assert "unknown frame" in str(e)


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in list(globals().items()) if k.startswith("test_")}.items()):
        fn()
        print(f"PASS {name}")
    print("6/6 PASS")
