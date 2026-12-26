"""Artifact schema tests for eval_thresholds.py (no torch/model needed)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_artifact as E  # noqa: E402

REQUIRED = [
    "schema", "created_utc", "lang", "model_dir", "weights_sha256", "best_epoch",
    "val_n", "device", "commit", "sweep", "best_t", "best_micro_f1",
    "fusions", "model_scores",
]


def _sample_payload() -> dict:
    return {
        "schema": "task9.eval_artifact.v1",
        "created_utc": "2026-12-26T00:00:00+00:00",
        "lang": "BG",
        "model_dir": "results/xlmr_multi_distill",
        "weights_sha256": "a" * 64,
        "best_epoch": 4,
        "val_n": 287,
        "device": "cpu",
        "commit": "d4eb24f" + "0" * 34,
        "sweep": [{"t": 0.4, "micro_f1": 0.376, "micro_precision": 0.4, "micro_recall": 0.35}],
        "best_t": 0.4,
        "best_micro_f1": 0.376,
        "fusions": {},
        "model_scores": {"XLM-R only (best t)": 0.376},
    }


def test_write_artifact_schema_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "eval_test.json"
        p = E.write_eval_artifact(out, _sample_payload())
        assert p == out
        payload = json.loads(out.read_text(encoding="utf-8"))
        for k in REQUIRED:
            assert k in payload, f"missing key: {k}"
        assert payload["schema"] == "task9.eval_artifact.v1"
        assert isinstance(payload["sweep"], list) and payload["sweep"]


def test_write_artifact_creates_parent_dirs():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "deep" / "dir" / "eval.json"
        E.write_eval_artifact(out, _sample_payload())
        assert out.is_file()


def test_git_commit_helper_returns_visible_value():
    c = E.git_commit()
    assert isinstance(c, str) and c, "commit must be non-empty"
    assert c == "git-unavailable" or (len(c) >= 7 and c.lower() == c), c


def test_default_out_path_convention():
    p = E.default_out_path("results/xlmr_multi_distill", "BG")
    assert p.name == "eval_xlmr_multi_distill_BG.json"
    assert p.parts[-2] == "results"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests OK")
