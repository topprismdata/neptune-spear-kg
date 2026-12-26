"""Torch-free artifact helpers for Task 9 threshold-sweep evaluation.

`eval_thresholds.py` (Mac, needs torch/transformers) imports these to persist
its sweep results as an auditable JSON artifact. Kept free of heavy imports so
the schema and semantic validation are testable on any node.

GPT review TASK9-ARTIFACT-GAP1 (REVISE) fixes implemented here:
- P1-T9-02: semantic validation, not just key presence (finite metrics in
  [0,1], sha256 shapes, best consistency with sweep, allow_nan=False)
- P1-T9-03: `pick_best_sweep` — earliest-max tie rule, all-zero F1 legal and
  yields the FIRST swept threshold (never a t outside the sweep set)
- atomic write (same-dir tmp + os.replace) so a crashed or repeated run can
  never leave a torn/half-written artifact
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "task9.eval_artifact.v2"
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
# Model forward inputs only — `labels` (loss target) and `weight` (trainer loss
# weighting) must be filtered out before model(**batch) at inference time.
MODEL_FORWARD_KEYS = ("input_ids", "attention_mask", "token_type_ids")
REQUIRED = [
    "schema", "created_utc", "lang", "model_dir", "weights_sha256", "best_epoch",
    "val_n", "device", "commit", "sweep", "best_t", "best_micro_f1",
    "fusions", "model_scores",
    # P1 evidence bindings (GPT review TASK9-ARTIFACT-GAP1 section 三)
    "training_meta_sha256", "val_split", "val_data_sha256",
]
OPTIONAL_NUMERIC = ("train_threshold", "max_len")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def filter_model_inputs(batch: dict) -> dict:
    """Keep only model-forward keys (drops trainer-only `labels`/`weight`)."""
    return {k: v for k, v in batch.items() if k in MODEL_FORWARD_KEYS}


def pick_best_sweep(sweep_rows: list[dict]) -> tuple[float, float]:
    """(best_t, best_micro_f1) — earliest row wins ties; all-zero F1 is legal
    and yields the FIRST swept threshold (never a t outside the sweep set)."""
    if not sweep_rows:
        raise ValueError("sweep must be non-empty")
    best_t, best_f1 = float(sweep_rows[0]["t"]), float(sweep_rows[0]["micro_f1"])
    for row in sweep_rows[1:]:
        if float(row["micro_f1"]) > best_f1:
            best_t, best_f1 = float(row["t"]), float(row["micro_f1"])
    return best_t, best_f1


def _validate(payload: dict) -> None:
    missing = [k for k in REQUIRED if k not in payload]
    if missing:
        raise ValueError(f"artifact payload missing keys: {missing}")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}, got {payload.get('schema')!r}")
    for key in ("weights_sha256", "training_meta_sha256", "val_data_sha256"):
        v = payload[key]
        if not (isinstance(v, str) and SHA_RE.match(v)):
            raise ValueError(f"{key} must be a 64-char lowercase sha256 hex, got {v!r}")
    val_n = payload["val_n"]
    if not (isinstance(val_n, int) and not isinstance(val_n, bool) and val_n > 0):
        raise ValueError(f"val_n must be a positive int, got {val_n!r}")
    epoch = payload["best_epoch"]
    if not (isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0):
        raise ValueError(f"best_epoch must be a positive int, got {epoch!r}")
    sweep = payload["sweep"]
    if not isinstance(sweep, list) or not sweep:
        raise ValueError("sweep must be a non-empty list")
    ts = []
    for row in sweep:
        for name in ("t", "micro_f1", "micro_precision", "micro_recall"):
            v = row.get(name)
            if (not isinstance(v, (int, float)) or isinstance(v, bool)
                    or v != v or v in (float("inf"), float("-inf"))):
                raise ValueError(f"sweep.{name} must be finite, got {v!r}")
        if not 0.0 <= float(row["micro_f1"]) <= 1.0:
            raise ValueError(f"sweep.micro_f1 out of [0,1]: {row['micro_f1']!r}")
        ts.append(float(row["t"]))
    if len(set(ts)) != len(ts):
        raise ValueError("sweep contains duplicate thresholds")
    bt, bf = payload["best_t"], payload["best_micro_f1"]
    if float(bt) not in ts:
        raise ValueError(f"best_t {bt!r} is not one of the swept thresholds {sorted(ts)}")
    exp_t, exp_f = pick_best_sweep(sweep)
    if float(bt) != exp_t or float(bf) != exp_f:
        raise ValueError(f"best ({bt},{bf}) inconsistent with sweep best ({exp_t},{exp_f})")
    for key in OPTIONAL_NUMERIC:
        if payload.get(key) is not None:
            v = payload[key]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v != v:
                raise ValueError(f"{key} must be a finite number or null, got {v!r}")
    json.dumps(payload, allow_nan=False)  # NaN/Infinity anywhere -> refuse to write


def write_eval_artifact(out_path: Path, payload: dict) -> Path:
    _validate(payload)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # atomic: same-dir tmp + os.replace, so a crashed/repeated run can never
    # leave a torn artifact behind
    fd, tmp = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError as e:
            print(f"[eval-artifact] WARN: failed to remove temp file {tmp}: {e!r}")
        raise
    return out_path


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


def new_payload(lang: str, model_dir: str, weights_sha256: str, best_epoch,
                val_n: int, device: str, commit: str, *,
                training_meta_sha256: str, val_split: str, val_data_sha256: str) -> dict:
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
        "training_meta_sha256": training_meta_sha256,
        "val_split": val_split,
        "val_data_sha256": val_data_sha256,
        "train_threshold": None,
        "fusion_enabled": None,
        "fusion_reason": None,
        "max_len": None,
    }
