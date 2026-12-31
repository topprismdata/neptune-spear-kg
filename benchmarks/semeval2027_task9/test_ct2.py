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


def test_text_frame_context():
    from ct2_data import text_ctx_block, text_frame_context

    assert text_frame_context([(), ()]) == "none annotated (every paragraph is annotated as having no framing)"
    s = text_frame_context([("Political",), ("Political", "Economic"), ()])
    assert "Political (x2)" in s and "Economic (x1)" in s
    assert "Political | Political+Economic | -" in s
    assert text_ctx_block([("Political",)]).startswith("Gold-standard text framings")


def test_st2_prompt_variants_and_text_ctx():
    """v3fs prompt must stay byte-identical; the other variants differ in the intended way."""
    import llm_st2_fewshot as fs

    base = fs._instruction(True, None)
    assert base.startswith("You are a news-framing analyst.")
    assert "The 14 possible framings and their meanings:" in base
    assert "Gold-standard text framings" not in base
    # v4b: plain frame list, no glosses
    plain = fs._instruction(False, None)
    assert "meanings:" not in plain and "Economic, Capacity_and_resources" in plain
    # text-ctx block inserted before the Rules section
    tc = fs._instruction(True, fs.text_ctx_block([("Political",), ()]))
    assert "Gold-standard text framings" in tc and tc.index("Gold-standard") < tc.index("Rules:")
    # variants: v4a has 9 examples, v3fs/v4b/v4c have 5
    assert len(fs.VARIANTS["v4a"][0]) == 9 and len(fs.VARIANTS["v3fs"][0]) == 5
    assert fs.VARIANTS["v4b"][1] is False  # glosses off
    assert fs.VARIANTS["v4c"][2] is False  # example article text off


def test_assemble_st2_vote_and_error_fill():
    from assemble_st2 import assemble

    def rec(img, pred, raw="[]"):
        return {"image": img, "pred": sorted(pred), "raw": raw}

    v1 = {"a.jpg": rec("a.jpg", ["Political"]), "b.jpg": rec("b.jpg", ["Economic"]),
          "c.jpg": rec("c.jpg", [], "ERROR: HTTP Error 422")}
    v2 = {"a.jpg": rec("a.jpg", ["Political"]), "b.jpg": rec("b.jpg", ["Morality"]),
          "c.jpg": rec("c.jpg", ["Health_and_safety"])}
    v3 = {"a.jpg": rec("a.jpg", ["Political", "Economic"]), "b.jpg": rec("b.jpg", ["Economic"]),
          "c.jpg": rec("c.jpg", ["Health_and_safety"])}
    fill = {"c.jpg": rec("c.jpg", ["Public_opinion"])}
    out = {p["image"]: p["pred"] for p in assemble([v1, v2, v3], fill, need=2)}
    assert out["a.jpg"] == ["Political"]      # 2 of 3 agree
    assert out["b.jpg"] == ["Economic"]       # 2 of 3 agree
    assert out["c.jpg"] == ["Public_opinion"]  # voter v1 errored -> fill
    # majority "no frame" yields []
    n1 = {"x.jpg": rec("x.jpg", [])}
    n2 = {"x.jpg": rec("x.jpg", [])}
    n3 = {"x.jpg": rec("x.jpg", ["Political"])}
    assert assemble([n1, n2, n3], None, need=2)[0]["pred"] == []


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"ALL {len(fns)} PASS")


