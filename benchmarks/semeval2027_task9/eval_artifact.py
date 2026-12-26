"""Torch-free artifact helpers for Task 9 threshold-sweep evaluation.

`eval_thresholds.py` (Mac, needs torch/transformers) imports these to persist
its sweep results as an auditable JSON artifact. Kept free of heavy imports so
the schema is testable on any node.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "task9.eval_artifact.v1"
REQUIRED = [
    "schema", "created_utc", "lang", "model_dir", "weights_sha256", "best_epoch",
    "val_n", "device", "commit", "sweep", "best_t", "best_micro_f1",
    "fusions", "model_scores",
]


def git_commit(cwd: Path = HERE) -> str:
    """Return HEAD sha, or a VISIBLE 'git-unavailable' marker (never silent)."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd,
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        print(f"[eval-artifact] git rev-parse failed rc={r.returncode}: {r.stderr.strip()[:120]}")
    except Exception as e:  # git binary missing / timeout — loud, then visible marker
        print(f"[eval-artifact] git unavailable: {e!r}")
    return "git-unavailable"


def default_out_path(model_arg: str, lang: str) -> Path:
    """results/eval_<modeldirname>_<LANG>.json under the benchmark dir."""
    return HERE / "results" / f"eval_{Path(model_arg).name}_{str(lang).upper()}.json"


def write_eval_artifact(out_path: Path, payload: dict) -> Path:
    missing = [k for k in REQUIRED if k not in payload]
    if missing:
        raise ValueError(f"artifact payload missing keys: {missing}")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}, got {payload.get('schema')!r}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return out_path


def new_payload(lang: str, model_dir: str, weights_sha256: str, best_epoch,
                val_n: int, device: str, commit: str) -> dict:
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lang": str(lang).upper(),
        "model_dir": model_dir,
        "weights_sha256": weights_sha256,
        "best_epoch": best_epoch,
        "val_n": val_n,
        "device": device,
        "commit": commit,
        "sweep": [],
        "best_t": None,
        "best_micro_f1": None,
        "fusions": {},
        "model_scores": {},
    }
