#!/usr/bin/env python3
"""Tests for the Subtask 2 (Framing in Images) harness.

Runs without GPU and without the corpus (cross-check against the official
scorer is skipped if the starting kit is absent).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ct2_data import FRAMES14, NONE, load_annotations, load_participant, load_st2b_text_frames, split_by_doc
from ct2_metrics import CLASSES, micro_macro_f1

DATA = HERE / "data" / "full-data"
SCORER = HERE / "data" / "starter-kit-v2" / "starter-kit-v2" / "subtask2a_2b" / "scorer-subtask-2.py"


def test_parse_annotations_crlf_bom_empty():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "annot.txt"
        p.write_bytes("\ufeffimg1.jpg\tPolitical\r\nimg2.jpg\r\nimg3.png\tPolitical\tEconomic\r\n\r\n".encode("utf-8"))
        rows = load_annotations(p)
    assert [r["image"] for r in rows] == ["img1.jpg", "img2.jpg", "img3.png"]
    assert rows[0]["frames"] == ("Political",)
    assert rows[1]["frames"] == ()  # None
    assert rows[2]["frames"] == ("Economic", "Political")


def test_participant_crlf():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "part.txt"
        p.write_bytes(b"a.jpg\r\nb.jpg\r\n")
        assert load_participant(p) == ["a.jpg", "b.jpg"]


def test_metrics_hand_computed():
    preds = [["Political"], [], ["Political", "Economic"]]
    golds = [["Political"], ["None"], ["Economic"]]
    m = micro_macro_f1(preds, golds)
    assert abs(m["micro_f1"] - 6 / 7) < 1e-12
    assert abs(m["per_class"]["Political"] - 2 / 3) < 1e-12
    assert abs(m["per_class"]["Economic"] - 1.0) < 1e-12
    assert m["per_class"]["None"] == 1.0
    expected_macro = (14.0 + 2 / 3) / 15
    assert abs(m["macro_f1"] - expected_macro) < 1e-12


def test_metrics_matches_official_scorer():
    """Cross-check micro/macro against the official starter-kit scorer."""
    if not SCORER.exists():
        print("SKIP official scorer cross-check (starter kit absent)")
        return
    spec = importlib.util.spec_from_file_location("official_scorer_st2", SCORER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gold = [["Political"], [], ["Economic"], ["Political", "Economic"]]
    pred = [["Political"], ["Political"], [], ["Economic"]]
    with tempfile.TemporaryDirectory() as td:
        gp, pp, fp = Path(td) / "g.tsv", Path(td) / "p.tsv", Path(td) / "frames.txt"
        gp.write_text("\n".join("\t".join([f"i{i}"] + g) for i, g in enumerate(gold)) + "\n", encoding="utf-8")
        pp.write_text("\n".join("\t".join([f"i{i}"] + p) for i, p in enumerate(pred)) + "\n", encoding="utf-8")
        fp.write_text("\n".join(FRAMES14) + "\n", encoding="utf-8")
        gl = mod._read_csv_input_file(str(gp))
        pl = mod._read_csv_input_file(str(pp))
        assert mod.correct_format(pl, gl, FRAMES14)
        off_macro, off_micro = mod.evaluate(pl, gl, list(FRAMES14))
    mine = micro_macro_f1(pred, gold)
    assert abs(mine["micro_f1"] - off_micro) < 1e-12, (mine["micro_f1"], off_micro)
    assert abs(mine["macro_f1"] - off_macro) < 1e-12, (mine["macro_f1"], off_macro)


def test_doc_split_no_overlap():
    rows = [{"doc": f"d{i // 3}", "image": f"d{i // 3}_{i}.jpg"} for i in range(30)]
    tr, va = split_by_doc(rows, val_frac=0.2, seed=7)
    assert not ({r["doc"] for r in tr} & {r["doc"] for r in va})
    assert len(tr) + len(va) == len(rows)


def test_2b_text_frames_mapping():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.txt"
        p.write_text("docA\t0\t10\tPolitical\ndocA\t10\t20\t\ndocB\t0\t5\tEconomic\tMorality\n", encoding="utf-8")
        m = load_st2b_text_frames(p)
    assert m["docA"] == frozenset({"Political"})
    assert m["docB"] == frozenset({"Economic", "Morality"})


def test_real_data_counts_if_present():
    if not (DATA / "6_training-final-training-data" / "EN" / "subtask-2-annotations.txt").exists():
        print("SKIP real-data counts (corpus absent)")
        return
    rows = load_annotations(DATA / "6_training-final-training-data" / "EN" / "subtask-2-annotations.txt")
    assert len(rows) == 196
    assert all(f in FRAMES14 for r in rows for f in r["frames"])
    assert len(load_participant(DATA / "3_dev-set-nov-release" / "EN" / "subtask-2a-participant.txt")) == 55
    assert len(load_participant(DATA / "3_dev-set-nov-release" / "EN" / "subtask-2b-participant.txt")) == 20
    assert CLASSES[-1] == NONE and len(CLASSES) == 15


def test_submit_st2_generate_and_validate():
    import importlib
    sub = importlib.import_module("submit_st2_test")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        part = td / "participant.txt"
        part.write_text("imgA.jpg\nimgB.png\n", encoding="utf-8")
        preds = td / "preds.json"
        preds.write_text(json.dumps([
            {"image": "imgA.jpg", "pred": ["Political"]},
            {"image": "imgB.png", "pred": []},
        ]), encoding="utf-8")
        rows = [(img, ["Political"] if img == "imgA.jpg" else []) for img in ["imgA.jpg", "imgB.png"]]
        assert sub.validate(rows, ["imgA.jpg", "imgB.png"]) == []
        bad = sub.validate([("imgA.jpg", ["Political"])], ["imgA.jpg", "imgB.png"])
        assert any("missing" in e for e in bad)
        bad2 = sub.validate([("imgA.jpg", ["Bogus"])], ["imgA.jpg"])
        assert any("invalid frame" in e for e in bad2)

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"ALL {len(fns)} PASS")


