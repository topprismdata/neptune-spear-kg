#!/usr/bin/env python3
"""Post-training evaluation: threshold sweep + optional LLM/XLM-R fusion on val split.

Loads the saved fine-tune (best checkpoint), verifies language applicability and
checkpoint identity via training_meta.json, scores the doc-stratified val split
(seed 7), sweeps decision thresholds, and reports fusion with the EN LLM zero-shot
predictions when available (LLM checkpoints are EN-only; other languages run single-model).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_lang_annotations, to_multilabel  # noqa: E402
from ct9_metrics import format_report, multilabel_scores  # noqa: E402
from eval_artifact import (  # noqa: E402
    default_out_path, filter_model_inputs, git_commit, new_payload,
    pick_best_sweep, sha256_file, write_eval_artifact,
)
from train_st1 import ParaDataset, doc_stratified_split, make_collate_fn  # noqa: E402
from train_utils import plan_eval, verify_model_contract  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="results/xlmr_en")
    ap.add_argument("--lang", default="EN", help="evaluation language (EN/BG/PT/RU); LLM fusion is EN-only")
    ap.add_argument("--llm-ckpt", default="results/llm_zeroshot_ds-flash-full_effort-default_n1981.json")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_dir = HERE / args.model_dir
    try:
        plan = plan_eval(model_dir, args.lang, llm_ckpt=HERE / args.llm_ckpt)
    except ValueError as e:
        raise SystemExit(f"[eval] model contract failed: {e}")
    if not plan["can_fuse"]:
        print(f"[single-model] {plan['reason']}", flush=True)
    meta = verify_model_contract(model_dir, args.lang)
    meta_path = model_dir / "training_meta.json"
    val_data_path = (Path(HERE) / "data/full-data/6_training-final-training-data"
                     / args.lang / "subtask-1-annotations-with-paragraphs.txt")
    artifact = new_payload(
        args.lang, args.model_dir, meta.get("weights_sha256"),
        meta.get("best", {}).get("epoch"), 0, device, git_commit(),
        training_meta_sha256=sha256_file(meta_path),
        val_split="doc_stratified_split(val_frac=0.15, seed=7)",
        val_data_sha256=sha256_file(val_data_path),
    )
    artifact["train_threshold"] = 0.25          # the train-t reference line below
    artifact["fusion_enabled"] = plan["can_fuse"]
    artifact["fusion_reason"] = plan["reason"]
    artifact["max_len"] = 256                    # ParaDataset default used here
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    paras = load_lang_annotations(HERE, args.lang)
    _, val, _ = doc_stratified_split(paras)  # same objects as paras
    val_dl = DataLoader(ParaDataset(val, tok), batch_size=32, collate_fn=make_collate_fn(tok))
    logits, labels = [], []
    with torch.no_grad():
        for b in val_dl:
            b = {k: v.to(device) for k, v in filter_model_inputs(b).items()}
            logits.append(model(**b).logits.cpu())
            labels.append(b["labels"].cpu())
    L = torch.cat(logits)
    Y = torch.cat(labels)
    probs = torch.sigmoid(L)

    artifact["val_n"] = len(val)
    gold = [frozenset(f for f in p.frames) for p in val]
    val_llm = None
    if plan["can_fuse"]:
        ckpt = json.loads((HERE / args.llm_ckpt).read_text())
        llm_by_idx = {int(d["id"]): frozenset(d["pred"]) for d in ckpt}
        idx_of = {id(p): i for i, p in enumerate(paras)}
        val_llm = [llm_by_idx.get(idx_of[id(p)], frozenset()) for p in val]

    print(f"val paragraphs={len(val)} lang={args.lang.upper()}")
    print("\n=== threshold sweep (XLM-R only) ===")
    best = (0, 0)
    xlmr_at_train_thresh = None
    for t in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        pred = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t) for i in range(len(val))]
        s = multilabel_scores(gold, pred)
        mark = " <--" if s["micro_f1"] > best[0] else ""
        if s["micro_f1"] > best[0]:
            best = (s["micro_f1"], t)
        print(f"t={t:.2f}  micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f}){mark}")
        if abs(t - 0.25) < 1e-9:
            xlmr_at_train_thresh = pred
        artifact["sweep"].append({"t": round(t, 2), "micro_f1": s["micro_f1"],
                                  "micro_precision": s["micro_precision"],
                                  "micro_recall": s["micro_recall"]})
    # artifact best derives from the stored rows (earliest-max rule) so it is
    # always consistent with the sweep table, including the all-zero F1 case
    artifact["best_t"], artifact["best_micro_f1"] = pick_best_sweep(artifact["sweep"])
    print(f"\nbest t={best[1]:.2f} f1={best[0]:.4f}")

    t_best = best[1]
    xlmr_best = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > t_best) for i in range(len(val))]
    if val_llm is not None:
        for name, fuse in [
            ("union (R-max)", lambda a, b: a | b),
            ("intersect (P-max)", lambda a, b: a & b),
        ]:
            fused = [fuse(l, x) for l, x in zip(val_llm, xlmr_best)]
            s = multilabel_scores(gold, fused)
            artifact["fusions"][name] = s["micro_f1"]
            print(f"fusion {name:<18} micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

        # high-confidence union: LLM ∪ {xlmr frames with p>0.5}
        xlmr_hi = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > 0.5) for i in range(len(val))]
        fused_hi = [l | x for l, x in zip(val_llm, xlmr_hi)]
        s = multilabel_scores(gold, fused_hi)
        artifact["fusions"]["LLM | XLM-R@0.5"] = s["micro_f1"]
        print(f"fusion LLM | XLM-R@0.5 micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")
        # LLM base + XLM-R fill when LLM predicts NONE
        for tt in [0.45, 0.5, 0.55]:
            fill = [frozenset(FRAMES14[j] for j in range(len(FRAMES14)) if probs[i, j] > tt) if not l else l for i, l in enumerate(val_llm)]
            s = multilabel_scores(gold, fill)
            artifact["fusions"][f"LLM+fill(NONE,t={tt})"] = s["micro_f1"]
            print(f"fusion LLM+fill(NONE,t={tt}) micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

    models = [("XLM-R only (best t)", xlmr_best), ("XLM-R (train t=0.25)", xlmr_at_train_thresh)]
    if val_llm is not None:
        models.insert(0, ("LLM only", val_llm))
    for name, pred in models:
        s = multilabel_scores(gold, pred)
        artifact["model_scores"][name] = s["micro_f1"]
        print(format_report(s, name) if name == "LLM only" else f"{name}: micro-F1={s['micro_f1']:.4f} (P={s['micro_precision']:.3f} R={s['micro_recall']:.3f})")

    out = default_out_path(args.model_dir, args.lang)
    write_eval_artifact(out, artifact)
    print(f"[artifact] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
