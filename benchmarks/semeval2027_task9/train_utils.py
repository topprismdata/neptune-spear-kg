#!/usr/bin/env python3
"""Shared, dependency-free helpers for Task9 training/eval contract:
- save_if_best(): checkpoint only when validation F1 strictly improves
- finalize_training(): write history.json + training_meta.json (incl. weights hash)
- verify_model_contract(): check model dir language applicability + checkpoint identity
- plan_eval(): decide whether LLM fusion applies (EN-only LLM checkpoints)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def save_if_best(f1, best_f1, save_fn):
    """Return updated best F1. Saves only when f1 is finite and strictly greater;
    NaN/Inf and equal scores never overwrite the existing best checkpoint."""
    if isinstance(f1, bool) or not isinstance(f1, (int, float)) or not math.isfinite(float(f1)):
        return best_f1
    f1 = float(f1)
    if f1 > best_f1:
        save_fn()
        return f1
    return best_f1


def weights_sha256(model_dir):
    """Hash checkpoint weights (and config/tokenizer files) to bind metadata to contents."""
    d = Path(model_dir)
    primary = [p for p in (d / "model.safetensors", d / "pytorch_model.bin") if p.is_file()]
    exclude = {"history.json", "training_meta.json", "training_args.bin"}
    files = primary or sorted(p for p in d.rglob("*") if p.is_file() and p.name not in exclude)
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.relative_to(d).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def finalize_training(out, *, model_name, langs, best, threshold, history):
    """Write history.json + training_meta.json, binding best epoch/F1 to checkpoint hash."""
    out = Path(out)
    wsha = weights_sha256(out)
    best_rec = dict(best)
    best_rec.update({
        "threshold": threshold,
        "weights_sha256": wsha,
        "val_split": "doc_stratified_split(seed=7, val_frac=0.15)",
        "model_dir": str(out.name),
    })
    history_payload = {"history": history, "best": best_rec}
    (out / "history.json").write_text(json.dumps(history_payload, ensure_ascii=False, indent=2),
                                      encoding="utf-8", newline="\n")
    meta = {
        "model": model_name,
        "langs": list(langs),
        "best": best_rec,
        "weights_sha256": wsha,
    }
    (out / "training_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8", newline="\n")
    return meta


def verify_model_contract(model_dir, lang):
    """Verify model applicability for `lang` and that weights match the recorded hash.
    Raises ValueError when verification is impossible (missing metadata/hash)."""
    d = Path(model_dir)
    if not (d / "config.json").is_file():
        raise ValueError(f"invalid model dir (config.json missing): {d}")
    meta_path = d / "training_meta.json"
    if not meta_path.is_file():
        raise ValueError(f"cannot verify language applicability: training_meta.json missing in {d}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    langs = [str(x).upper() for x in meta.get("langs", [])]
    if str(lang).upper() not in langs:
        raise ValueError(f"model was not trained for lang={lang} (trained on {langs})")
    expected = meta.get("weights_sha256")
    if not expected:
        raise ValueError(f"training_meta.json missing weights_sha256 in {d}")
    actual = weights_sha256(d)
    if actual != expected:
        raise ValueError(f"checkpoint identity mismatch in {d}: metadata={expected[:12]} actual={actual[:12]}")
    return meta


def plan_eval(model_dir, lang, llm_ckpt=None):
    """Return the evaluation contract for (model_dir, lang, llm_ckpt).
    LLM checkpoints are EN-only; other languages are evaluated single-model (XLM-R only)."""
    verify_model_contract(model_dir, lang)
    lang_u = str(lang).upper()
    ckpt = Path(llm_ckpt) if llm_ckpt is not None else None
    if lang_u != "EN":
        return {
            "lang": lang_u,
            "can_fuse": False,
            "llm_ckpt": None,
            "reason": f"single-model: LLM checkpoint is EN-only; lang={lang_u} evaluated as XLM-R only",
        }
    if ckpt is None or not ckpt.is_file():
        return {
            "lang": lang_u,
            "can_fuse": False,
            "llm_ckpt": None,
            "reason": "single-model: LLM checkpoint missing; XLM-R only",
        }
    return {"lang": lang_u, "can_fuse": True, "llm_ckpt": str(ckpt), "reason": ""}
