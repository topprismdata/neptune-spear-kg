"""Artifact schema + semantic validation tests for eval_artifact.py (no torch)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_artifact as E  # noqa: E402

SHA = "a" * 64
REQUIRED = [
    "schema", "created_utc", "lang", "model_dir", "weights_sha256", "best_epoch",
    "val_n", "device", "commit", "sweep", "best_t", "best_micro_f1",
    "fusions", "model_scores",
    "training_meta_sha256", "val_split", "val_data_sha256",
]


def _payload(**over) -> dict:
    p = {
        "schema": E.SCHEMA,
        "created_utc": "2026-12-26T00:00:00+00:00",
        "lang": "BG",
        "model_dir": "results/xlmr_multi_distill",
        "weights_sha256": SHA,
        "best_epoch": 4,
        "val_n": 287,
        "device": "cpu",
        "commit": "4969d02" + "0" * 35,
        "sweep": [
            {"t": 0.25, "micro_f1": 0.350, "micro_precision": 0.40, "micro_recall": 0.31},
            {"t": 0.40, "micro_f1": 0.376, "micro_precision": 0.41, "micro_recall": 0.35},
        ],
        "best_t": 0.4,
        "best_micro_f1": 0.376,
        "fusions": {},
        "model_scores": {"XLM-R only (best t)": 0.376},
        "training_meta_sha256": SHA,
        "val_split": "doc_stratified_split(val_frac=0.15, seed=7)",
        "val_data_sha256": SHA,
    }
    p.update(over)
    return p


def _expect_value_error(payload, why):
    try:
        E.write_eval_artifact(Path(tempfile.gettempdir()) / "_never.json", payload)
    except ValueError as e:
        return e
    raise AssertionError(f"accepted invalid payload ({why})")


def test_write_artifact_schema_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "eval_test.json"
        p = E.write_eval_artifact(out, _payload())
        assert p == out
        payload = json.loads(out.read_text(encoding="utf-8"))
        for k in REQUIRED:
            assert k in payload, f"missing key: {k}"


def test_write_artifact_creates_parent_dirs():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "deep" / "dir" / "eval.json"
        E.write_eval_artifact(out, _payload())
        assert out.is_file()


def test_git_commit_helper_returns_visible_value():
    c = E.git_commit()
    assert isinstance(c, str) and c, "commit must be non-empty"
    assert c == "git-unavailable" or (len(c) >= 7 and c.lower() == c), c


def test_default_out_path_convention():
    p = E.default_out_path("results/xlmr_multi_distill", "BG")
    assert p.name == "eval_xlmr_multi_distill_BG.json"
    assert p.parts[-2] == "results"


def test_negative_incomplete_artifact_rejected():
    p = _payload()
    p["sweep"] = []
    p["val_n"] = 0
    assert _expect_value_error(p, "empty sweep + val_n=0")


def test_negative_nan_best_f1_rejected():
    assert _expect_value_error(_payload(best_micro_f1=float("nan")), "NaN best_micro_f1")


def test_negative_best_t_outside_sweep_rejected():
    assert _expect_value_error(_payload(best_t=0.0, best_micro_f1=0.0),
                               "best_t=0 not in sweep set")


def test_negative_bad_sha_rejected():
    assert _expect_value_error(_payload(weights_sha256=""), "empty weights sha")
    assert _expect_value_error(_payload(training_meta_sha256="zz"), "non-hex meta sha")


def test_pick_best_all_zero_returns_first_threshold():
    rows = [{"t": 0.25, "micro_f1": 0.0, "micro_precision": 0.0, "micro_recall": 0.0},
            {"t": 0.40, "micro_f1": 0.0, "micro_precision": 0.0, "micro_recall": 0.0}]
    assert E.pick_best_sweep(rows) == (0.25, 0.0)  # first swept t, never 0


def test_pick_best_tie_earliest_wins():
    rows = [{"t": 0.30, "micro_f1": 0.5, "micro_precision": 0.5, "micro_recall": 0.5},
            {"t": 0.45, "micro_f1": 0.5, "micro_precision": 0.5, "micro_recall": 0.5}]
    assert E.pick_best_sweep(rows) == (0.30, 0.5)


def test_filter_model_inputs_drops_trainer_keys():
    batch = {"input_ids": 1, "attention_mask": 2, "token_type_ids": 3,
             "labels": 4, "weight": 5}
    assert E.filter_model_inputs(batch) == {"input_ids": 1, "attention_mask": 2,
                                            "token_type_ids": 3}


def test_allow_nan_false_refuses_nan_anywhere():
    p = _payload()
    p["fusions"]["x"] = float("inf")
    assert _expect_value_error(p, "inf in fusions")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests OK")
