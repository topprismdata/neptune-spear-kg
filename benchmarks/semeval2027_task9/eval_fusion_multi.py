#!/usr/bin/env python3
"""Fusion evaluation for any Task 9 ST1 language: XLM-R (multi) + LLM zero-shot on the val split.

LLM zero-shot checkpoints for BG/PT/RU come from:
  llm_zeroshot.py --lang BG --val-only
Their ids are indices into the full per-language paragraph list (load_lang_annotations),
so they line up with the val objects returned by doc_stratified_split(seed=7).

Usage:
  python3 eval_fusion_multi.py --lang BG --model-dir results/xlmr_multi_distill3 \
      --llm-ckpt results/llm_zeroshot_ds-flash_effort-default_langBG_val.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_lang_annotations  # noqa: E402
from ct9_metrics import multilabel_scores  # noqa: E402
from eval_artifact import filter_model_inputs  # noqa: E402
from train_st1 import ParaDataset, doc_stratified_split, make_collate_fn  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="results/xlmr_multi_distill3")
    ap.add_argument("--lang", required=True, choices=["EN", "BG", "PT", "RU"])
    ap.add_argument("--llm-ckpt", required=True)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_dir = HERE / args.model_dir
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    paras = load_lang_annotations(HERE, args.lang)
    _, val, _ = doc_stratified_split(paras)
    val_dl = DataLoader(ParaDataset(val, tok), batch_size=32,
                        collate_fn=make_collate_fn(tok))
    logits = []
    with torch.no_grad():
        for b in val_dl:
            b = {k: v.to(device) for k, v in filter_model_inputs(b).items()}
            logits.append(model(**b).logits.cpu())
    probs = torch.sigmoid(torch.cat(logits))
    gold = [frozenset(p.frames) for p in val]

    ckpt = json.loads((HERE / args.llm_ckpt).read_text())
    llm_by_idx = {int(d["id"]): frozenset(d["pred"]) for d in ckpt}
    idx_of = {id(p): i for i, p in enumerate(paras)}
    missing = sum(1 for p in val if idx_of[id(p)] not in llm_by_idx)
    val_llm = [llm_by_idx.get(idx_of[id(p)], frozenset()) for p in val]

    out = {"lang": args.lang, "n_val": len(val), "llm_missing": missing, "sweep": {}}
    print(f"lang={args.lang} val={len(val)} llm_missing={missing}")

    best = (0.0, 0.0)
    for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        pred = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t)
                for i in range(len(val))]
        s = multilabel_scores(gold, pred)
        if s["micro_f1"] > best[0]:
            best = (s["micro_f1"], t)
        out["sweep"][str(t)] = s["micro_f1"]
        mark = " <--" if s["micro_f1"] == best[0] else ""
        print(f"t={t:.2f} micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f}){mark}")

    t_best = best[1]
    out["xlmr_best_t"], out["xlmr_best_f1"] = t_best, best[0]
    xlmr_best = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t_best)
                 for i in range(len(val))]
    xlmr_hi = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > 0.5)
               for i in range(len(val))]

    def score(name, preds):
        s = multilabel_scores(gold, preds)
        out[name] = s["micro_f1"]
        print(f"{name:<28} micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

    score("llm_only", val_llm)
    score("xlmr_only", xlmr_best)
    score("union", [a | b for a, b in zip(val_llm, xlmr_best)])
    score("intersect", [a & b for a, b in zip(val_llm, xlmr_best)])
    score("llm_or_xlmr@0.5", [a | b for a, b in zip(val_llm, xlmr_hi)])
    for tt in [0.45, 0.5, 0.55]:
        fill = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > tt) if not l else l
                for i, l in enumerate(val_llm)]
        score(f"llm_fill_NONE_t{tt}", fill)

    out_path = HERE / "results" / f"fusion_multi_{args.lang}.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
