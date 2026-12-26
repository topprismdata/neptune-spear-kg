#!/usr/bin/env python3
"""SemEval 2027 Task 9 Subtask-1 prediction for unlabeled splits (dev/test release).

Usage:
  python predict_st1.py --model-dir results/xlmr_multi_distill --lang EN \\
      --participant data/test/EN/subtask-1-participant.txt \\
      --raw-dir data/test/EN/raw-documents \\
      --threshold 0.50 --out results/submission_EN.txt \\
      [--llm-ckpt results/llm_zeroshot_test_EN.json --llm-hi 0.5]

Fails closed on: model contract failure (training_meta.json + weights sha256),
missing/invalid threshold, missing LLM ids (fusion mode), and submission
validation against the participant file (write_submission + validate_submission).
LLM checkpoint ids are 0-based indices into the (lang-filtered) paragraph list.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import load_test_paragraphs  # noqa: E402
from ct9_submission import (  # noqa: E402
    frames_from_probs, fuse_union_hi, validate_submission, write_run_meta, write_submission,
)
from llm_ckpt import load_done_ckpt  # noqa: E402
from train_utils import verify_model_contract  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_llm_preds(ckpt_path: str | Path, n: int) -> list[frozenset[str]]:
    """Load per-paragraph LLM predictions; every index 0..n-1 must be present and non-ERROR."""
    done = load_done_ckpt(ckpt_path, required_keys=("id", "pred"))
    missing = [i for i in range(n) if str(i) not in done]
    if missing:
        raise ValueError(
            f"LLM checkpoint {Path(ckpt_path).name} missing {len(missing)}/{n} paragraph ids "
            f"(first: {missing[:5]})"
        )
    return [frozenset(done[str(i)].get("pred") or []) for i in range(n)]


def predict_probs(model_dir: str | Path, paragraphs, max_len: int = 256,
                  batch_size: int = 32, device: str | None = None) -> list[list[float]]:
    """Run the XLM-R classifier and return per-frame sigmoid probabilities."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    probs: list[list[float]] = []
    with torch.no_grad():
        for i in range(0, len(paragraphs), batch_size):
            texts = [p.text for p in paragraphs[i:i + batch_size]]
            enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs.extend(torch.sigmoid(logits).cpu().tolist())
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Task 9 ST1 prediction for an unlabeled split")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--lang", default="EN", help="EN/BG/PT/RU")
    ap.add_argument("--participant", required=True, help="participant file: file-name<TAB>start<TAB>end")
    ap.add_argument("--raw-dir", required=True, help="directory with raw .txt documents")
    ap.add_argument("--threshold", type=float, required=True,
                    help="decision threshold for XLM-R frames (explicit; from the val sweep)")
    ap.add_argument("--out", required=True, help="output submission file")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--offset-mode", default="auto", choices=["auto", "given", "raw", "recover"])
    ap.add_argument("--llm-ckpt", default=None, help="optional LLM checkpoint for fusion (EN only)")
    ap.add_argument("--llm-hi", type=float, default=0.5,
                    help="XLM-R probability threshold inside the union fusion (default 0.5)")
    ap.add_argument("--dry-run", action="store_true", help="load/validate inputs only, no model run")
    args = ap.parse_args(argv)

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        model_dir = HERE / args.model_dir
    try:
        contract = verify_model_contract(model_dir, args.lang)
    except ValueError as exc:
        raise SystemExit(f"[predict] model contract failed: {exc}")
    print(f"[predict] model={model_dir.name} lang={contract['langs']} "
          f"best={contract.get('best', {}).get('epoch')} "
          f"weights={str(contract.get('weights_sha256'))[:12]}", flush=True)

    paras, modes = load_test_paragraphs(args.participant, args.raw_dir, lang_prefix=None,
                                       offset_mode=args.offset_mode)
    if not paras:
        raise SystemExit("[predict] no paragraphs loaded from participant file")
    mode_counts = {m: list(modes.values()).count(m) for m in sorted(set(modes.values()))}
    print(f"[predict] paragraphs={len(paras)} docs={len({p.doc for p in paras})} "
          f"offset_mode_counts={mode_counts}", flush=True)

    if args.dry_run:
        return 0

    probs = predict_probs(model_dir, paras, max_len=args.max_len)
    if args.llm_ckpt:
        if args.lang.upper() != "EN":
            raise SystemExit("[predict] --llm-ckpt fusion is EN-only (LLM checkpoints are EN)")
        try:
            llm_preds = load_llm_preds(args.llm_ckpt, len(paras))
        except ValueError as exc:
            raise SystemExit(f"[predict] LLM fusion failed: {exc}")
        preds = fuse_union_hi(probs, llm_preds, hi=args.llm_hi)
        print(f"[predict] fusion LLM | XLM-R@{args.llm_hi}", flush=True)
    else:
        preds = frames_from_probs(probs, args.threshold)

    out = Path(args.out)
    n = write_submission(out, paras, preds)
    issues = validate_submission(out, args.participant)
    if issues:
        raise SystemExit(f"[predict] submission validation FAILED ({len(issues)} issues): {issues[:10]}")
    mp = write_run_meta(out, {
        "script": "benchmarks/semeval2027_task9/predict_st1.py",
        "lang": args.lang,
        "model_dir": str(model_dir),
        "model_weights_sha256": contract.get("weights_sha256"),
        "best": contract.get("best"),
        "threshold": args.threshold,
        "fusion": {"llm_ckpt": args.llm_ckpt, "llm_hi": args.llm_hi} if args.llm_ckpt else None,
        "n_rows": n,
        "n_docs": len({p.doc for p in paras}),
        "offset_modes_by_doc": modes,
        "offset_mode_counts": mode_counts,
    })
    print(f"[predict] wrote {n} rows -> {out} (validated OK); meta -> {mp.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
