#!/usr/bin/env python3
"""XLM-R multi-label fine-tune for SemEval 2027 Task 9 Subtask 1 — MULTILINGUAL.

Loads EN/BG/PT/RU final training data, per-language doc-stratified 85/15 split
(seed 7, no paragraph leakage), trains one multilingual XLM-R on the union, and
reports overall + per-language micro-F1 each epoch.

Usage: python3 train_st1_multi.py [--model xlm-roberta-base] [--epochs 4] [--batch 16]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_lang_annotations  # noqa: E402
from train_st1 import (  # noqa: E402
    ParaDataset, WeightedBCE, micro_f1_from_logits, doc_stratified_split, make_collate_fn,
    LengthBucketBatchSampler,
)
from train_utils import finalize_training, save_if_best  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE / "data/full-data/6_training-final-training-data"


def load_lang(lang: str):
    return load_lang_annotations(HERE, lang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--langs", default="EN,BG,PT,RU")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--thresh", type=float, default=0.25)
    ap.add_argument("--out", default="results/xlmr_multi")
    ap.add_argument("--augment-pseudo", action="append", default=None, help="pseudo jsonl (repeatable, e.g. EN+BG dev labels) added with --pseudo-weight")
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--bucket-by-length", action="store_true",
                    help="length-bucketed batches (3.6x faster than fixed padding; batch order shuffled each epoch)")
    args = ap.parse_args()

    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[multi] device={device} model={args.model} langs={args.langs}", flush=True)

    train, val = [], []
    val_lang_of: list[str] = []   # language of each val paragraph
    lang_stats = {}
    for L in args.langs.split(","):
        ps = load_lang(L)
        tr, va, _ = doc_stratified_split(ps)
        train += tr
        val += va
        val_lang_of += [L] * len(va)
        lang_stats[L] = {"paras": len(ps), "train": len(tr), "val": len(va)}
    train_weights = [1.0] * len(train)
    if args.augment_pseudo:
        from ct9_data import Paragraph
        for pf in args.augment_pseudo:
            pseudo_rows = [json.loads(l) for l in (HERE / pf).read_text().splitlines() if l.strip()]
            pseudo_paras = [Paragraph(r["doc"], r["start"], r["end"], tuple(r["frames"]), r["text"]) for r in pseudo_rows if not r.get("error")]
            train += pseudo_paras
            train_weights += [args.pseudo_weight] * len(pseudo_paras)
            print(f"[multi] +pseudo[{pf}]={len(pseudo_paras)} (weight={args.pseudo_weight})", flush=True)
    print(f"[multi] train={len(train)} val={len(val)} per-lang={json.dumps(lang_stats)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(FRAMES14), problem_type="multi_label_classification"
    ).to(device)

    collate = make_collate_fn(tok)
    if args.bucket_by_length:
        lengths = [len(tok(p.text, truncation=True, max_length=args.max_len)["input_ids"]) for p in train]
        train_dl = DataLoader(ParaDataset(train, tok, args.max_len, sample_weights=train_weights),
                              batch_sampler=LengthBucketBatchSampler(lengths, args.batch, shuffle=True),
                              collate_fn=collate)
    else:
        train_dl = DataLoader(ParaDataset(train, tok, args.max_len, sample_weights=train_weights), batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(ParaDataset(val, tok, args.max_len), batch_size=args.batch * 2, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    real_train = [p for p, w in zip(train, train_weights) if w == 1.0]
    frame_ct = Counter(f for p in real_train for f in p.frames)
    weights = torch.tensor([min(8.0, (len(real_train) / max(1, frame_ct.get(f, 1))) ** 0.5) for f in FRAMES14])
    print("[multi] pos_weight:", {f: round(w, 2) for f, w in zip(FRAMES14, weights.tolist())}, flush=True)
    bce = WeightedBCE(pos_weight=weights.to(device))

    history = []
    best = {"f1": -math.inf, "epoch": -1}
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = bce(logits, batch["labels"], batch["weight"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()

        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**{k: v for k, v in batch.items() if k != "weight"}).logits
                all_logits.append(logits.cpu())
                all_labels.append(batch["labels"].cpu())
        L = torch.cat(all_logits); Y = torch.cat(all_labels)
        p, r, f = micro_f1_from_logits(L, Y, args.thresh)
        per_lang = {}
        preds = (torch.sigmoid(L) > args.thresh).float()
        for lang in args.langs.split(","):
            idx = [i for i, lg in enumerate(val_lang_of) if lg == lang]
            if not idx:
                continue
            pi, yi = preds[idx], Y[idx]
            tp = ((pi == 1) & (yi == 1)).sum().item()
            fp = ((pi == 1) & (yi == 0)).sum().item()
            fn = ((pi == 0) & (yi == 1)).sum().item()
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            per_lang[lang] = round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0
        ep_info = {"epoch": ep, "train_loss": round(running / len(train_dl), 4),
                   "val_micro_f1": round(f, 4), "val_p": round(p, 3), "val_r": round(r, 3),
                   "per_lang_f1": per_lang, "secs": round(time.time() - t0)}
        history.append(ep_info)
        print(f"[multi] epoch {ep}: loss={ep_info['train_loss']} overall={f:.4f} (P={p:.3f} R={r:.3f}) per-lang={per_lang} {ep_info['secs']}s", flush=True)
        # Save checkpoint ONLY when val F1 strictly improves (best checkpoint = eval target)
        prev_best = best["f1"]
        def _save_best():
            model.save_pretrained(out)
            tok.save_pretrained(out)
        best["f1"] = save_if_best(f, prev_best, _save_best)
        if best["f1"] > prev_best:
            best["epoch"] = ep
    finalize_training(out, model_name=args.model, langs=args.langs.split(","),
                      best=best, threshold=args.thresh, history=history)
    print(f"[multi] DONE best overall val_micro_f1={best['f1']:.4f} @ epoch {best['epoch']} -> {out}", flush=True)


if __name__ == "__main__":
    main()
