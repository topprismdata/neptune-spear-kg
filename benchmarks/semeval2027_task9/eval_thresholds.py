#!/usr/bin/env python3
"""Post-training evaluation: threshold sweep + LLM/XLM-R fusion on val split.

Loads the saved fine-tune, scores the same doc-stratified val split (seed 7),
sweeps decision thresholds, and reports fusion with the LLM zero-shot
predictions (n1981 checkpoint covers every training paragraph).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, to_multilabel  # noqa: E402
from ct9_metrics import format_report, multilabel_scores  # noqa: E402
from train_st1 import ParaDataset, doc_stratified_split, load_en  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="results/xlmr_en")
    ap.add_argument("--llm-ckpt", default="results/llm_zeroshot_ds-flash-full_effort-default_n1981.json")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_dir = HERE / args.model_dir
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    paras = load_en(HERE)
    _, val, _ = doc_stratified_split(paras)  # same objects as paras
    val_dl = DataLoader(ParaDataset(val, tok), batch_size=32)
    logits, labels = [], []
    with torch.no_grad():
        for b in val_dl:
            b = {k: v.to(device) for k, v in b.items()}
            logits.append(model(**b).logits.cpu())
            labels.append(b["labels"].cpu())
    L = torch.cat(logits)
    Y = torch.cat(labels)
    probs = torch.sigmoid(L)

    # LLM predictions aligned with val paragraphs
    ckpt = json.loads((HERE / args.llm_ckpt).read_text())
    llm_by_idx = {int(d["id"]): frozenset(d["pred"]) for d in ckpt}
    idx_of = {id(p): i for i, p in enumerate(paras)}
    val_llm = [llm_by_idx.get(idx_of[id(p)], frozenset()) for p in val]
    gold = [frozenset(f for f in p.frames) for p in val]

    print(f"val paragraphs={len(val)}")
    print("\n=== threshold sweep (XLM-R only) ===")
    best = (0, 0)
    for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        pred = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t) for i in range(len(val))]
        s = multilabel_scores(gold, pred)
        mark = " <--" if s["micro_f1"] > best[0] else ""
        if s["micro_f1"] > best[0]:
            best = (s["micro_f1"], t)
        print(f"t={t:.2f}  micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f}){mark}")
        if abs(t - 0.25) < 1e-9:
            xlmr_at_train_thresh = pred
    print(f"\nbest t={best[1]:.2f} f1={best[0]:.4f}")

    # fusion at the best threshold
    t_best = best[1]
    xlmr_best = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t_best) for i in range(len(val))]
    for name, fuse in [
        ("union (R-max)", lambda a, b: a | b),
        ("intersect (P-max)", lambda a, b: a & b),
    ]:
        fused = [fuse(l, x) for l, x in zip(val_llm, xlmr_best)]
        s = multilabel_scores(gold, fused)
        print(f"fusion {name:<18} micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

    # high-confidence union: LLM ∪ {xlmr frames with p>0.5}
    xlmr_hi = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > 0.5) for i in range(len(val))]
    fused_hi = [l | x for l, x in zip(val_llm, xlmr_hi)]
    s = multilabel_scores(gold, fused_hi)
    print(f"fusion LLM | XLM-R@0.5 micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")
    # LLM base + XLM-R fill when LLM predicts NONE
    for tt in [0.45, 0.5, 0.55]:
        fill = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > tt) if not l else l for i, l in enumerate(val_llm)]
        s = multilabel_scores(gold, fill)
        print(f"fusion LLM+fill(NONE,t={tt}) micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

    for name, pred in [("LLM only", val_llm), ("XLM-R only (best t)", xlmr_best), ("XLM-R (train t=0.25)", xlmr_at_train_thresh)]:
        s = multilabel_scores(gold, pred)
        print(format_report(s, name) if name == "LLM only" else f"{name}: micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")


if __name__ == "__main__":
    main()
