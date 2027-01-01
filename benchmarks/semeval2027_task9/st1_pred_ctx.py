#!/usr/bin/env python3
"""Predict per-paragraph ST1 frames with the XLM-R model and emit ST2 text-ctx sequences.

Why: Subtask 2a ships only image + article text (no gold ST1 text frames, unlike 2b).
At test time we can run our ST1 model on the article paragraphs to synthesise a
text-ctx block for the VLM prompt.

Targets:
  --target val    ST2 EN val docs (39; they are ST1 train docs -> in-sample upper bound)
  --target dev2a  ST2 2a EN dev docs (55; unseen by the ST1 model -> real test-day proxy)

Output JSON: {doc_stem: [[frame, ...], ...]} in paragraph order (empty list = NONE).

Usage:
  python3 st1_pred_ctx.py --target val  --out results/pred_ctx_val.json
  python3 st1_pred_ctx.py --target dev2a --out results/pred_ctx_dev2a.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct2_data import dev_root, load_st2_train, split_by_doc  # noqa: E402
from ct9_data import FRAMES14, load_lang_annotations, load_test_paragraphs  # noqa: E402

I2LABEL = {i: f for i, f in enumerate(FRAMES14)}

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/full-data"


def predict_texts(texts: list[str], model_dir: str, threshold: float,
                  max_len: int = 256, batch: int = 32) -> list[list[str]]:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    out: list[list[str]] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            probs = torch.sigmoid(model(**enc).logits).cpu()
            for row in probs:
                out.append([I2LABEL[j] for j in range(len(row)) if row[j].item() >= threshold])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["val", "dev2a"], required=True)
    ap.add_argument("--model-dir", default=str(HERE / "results/xlmr_multi_distill3"))
    ap.add_argument("--threshold", type=float, default=0.50, help="EN d3 sweep threshold")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.target == "val":
        _, val = split_by_doc(load_st2_train("EN", DATA))
        want = {r["doc"] for r in val}
        paras = [p for p in load_lang_annotations(str(HERE), "EN")
                 if Path(p.doc).stem in want]
        items = [(Path(p.doc).stem, p.start, p.text) for p in paras]
    else:
        droot = dev_root("EN", DATA)
        ps, _ = load_test_paragraphs(droot / "subtask-1-participant.txt",
                                     droot / "raw-documents", lang_prefix="EN_")
        items = [(Path(p.doc).stem, p.start, p.text) for p in ps]

    items.sort(key=lambda t: (t[0], t[1]))
    preds = predict_texts([t[2] for t in items], args.model_dir, args.threshold)
    seq: dict[str, list[list[str]]] = {}
    for (doc, _s, _t), fr in zip(items, preds):
        seq.setdefault(doc, []).append(fr)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(seq, indent=1))
    n_par = sum(len(v) for v in seq.values())
    n_fr = sum(1 for v in seq.values() for fr in v for _ in fr)
    n_none = sum(1 for v in seq.values() for fr in v if not fr)
    print(f"[st1-pred-ctx] target={args.target} docs={len(seq)} paras={n_par} "
          f"frames={n_fr} none_paras={n_none} -> {args.out}")


if __name__ == "__main__":
    main()
