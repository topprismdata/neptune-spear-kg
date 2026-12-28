#!/usr/bin/env python3
"""XLM-R multi-label fine-tune for SemEval 2027 Task 9 Subtask 1 (EN).

Runs on laptop MPS (2k paragraphs is tiny) or CUDA. Doc-level stratified split
85/15 to avoid paragraph leakage. Threshold 0.5; report micro-F1 per epoch.

Usage: python3 train_st1.py [--model xlm-roberta-base] [--epochs 4] [--batch 16]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, Paragraph, load_annotations, load_raw_documents, resolve_true_offsets  # noqa: E402
from train_utils import finalize_training, save_if_best  # noqa: E402

HERE = Path(__file__).resolve().parent
LABEL2I = {f: i for i, f in enumerate(FRAMES14)}


def load_en(base: Path):
    final = base / "data/full-data/6_training-final-training-data/EN"
    paras = load_annotations(final / "subtask-1-annotations-with-paragraphs.txt")
    docs = load_raw_documents(final / "raw-documents")
    resolve_true_offsets(paras, docs)  # warms monotonic search; texts used directly
    return paras


def doc_stratified_split(paras: list[Paragraph], val_frac: float = 0.15, seed: int = 7):
    """Split by document, stratified by each doc's dominant frame."""
    doc_frames: dict[str, list[Paragraph]] = {}
    for p in paras:
        doc_frames.setdefault(p.doc, []).append(p)
    def doc_profile(ps):
        c = Counter()
        for p in ps:
            c.update(p.frames)
        return c.most_common(1)[0][0] if c else "NONE"
    by_label: dict[str, list[str]] = {}
    for d, ps in doc_frames.items():
        by_label.setdefault(doc_profile(ps), []).append(d)
    rng = random.Random(seed)
    val_docs: set[str] = set()
    for label, docs_ in sorted(by_label.items()):
        rng.shuffle(docs_)
        k = max(1, round(len(docs_) * val_frac))
        val_docs.update(docs_[:k])
    train = [p for d, ps in doc_frames.items() if d not in val_docs for p in ps]
    val = [p for d, ps in doc_frames.items() if d in val_docs for p in ps]
    return train, val, val_docs


class ParaDataset(Dataset):
    """Paragraph dataset for XLM-R multi-label fine-tuning.

    dynamic_padding=True (default) returns unpadded token lists and expects
    `make_collate_fn(tokenizer)` as the DataLoader collate_fn: each batch is
    padded to its own longest sequence. The old fixed padding (max_len=256)
    wasted 71% of positions on this corpus (mean 74 tokens) and cost ~5.5x
    the compute of a per-batch padded one.
    """

    def __init__(self, paras, tokenizer, max_len=256, sample_weights=None, dynamic_padding=True):
        self.paras = paras
        self.tok = tokenizer
        self.max_len = max_len
        self.sample_weights = sample_weights
        self.dynamic_padding = dynamic_padding

    def __len__(self):
        return len(self.paras)

    def __getitem__(self, i):
        p = self.paras[i]
        target = torch.zeros(len(FRAMES14))
        for f in p.frames:
            target[LABEL2I[f]] = 1.0
        w = torch.tensor(self.sample_weights[i] if self.sample_weights else 1.0)
        if self.dynamic_padding:
            enc = self.tok(p.text, truncation=True, max_length=self.max_len)
            return {"input_ids": enc["input_ids"], "labels": target, "weight": w}
        enc = self.tok(p.text, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        out = {**{k: v.squeeze(0) for k, v in enc.items()}, "labels": target}
        out["weight"] = w
        return out


def make_collate_fn(tokenizer):
    """Pad a batch to its longest sequence (dynamic padding), not to max_len."""
    pad_id = tokenizer.pad_token_id

    def collate(batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.stack([b["labels"] for b in batch]),
            "weight": torch.stack([b["weight"] for b in batch]),
        }
    return collate


class LengthBucketBatchSampler:
    """Length-bucketed batches: sort samples by token length, chunk into
    batches of `batch_size`, then shuffle the batch order each epoch.

    Keeps within-batch padding minimal (99.6% of positions are real tokens vs
    49.5% for random batches and 29% for fixed max_len=256) while training stays
    stochastic at batch granularity. Measured 3.6x faster than fixed padding
    (8.59 -> 2.35 s/batch with batch=16 on CPU, xlm-roberta-base).
    """

    def __init__(self, lengths, batch_size, shuffle=True, seed=0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(batches)
            self.epoch += 1
        yield from batches


class WeightedBCE(torch.nn.Module):
    """BCE where each sample carries its own weight (pseudo examples < 1)."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, labels, sample_w):
        base = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=self.pos_weight, reduction="none")
        return (base.mean(dim=1) * sample_w).sum() / sample_w.sum()


def micro_f1_from_logits(logits, labels, thresh=0.5):
    preds = (torch.sigmoid(logits) > thresh).float()
    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--bucket-by-length", action="store_true",
                    help="length-bucketed batches (3.6x faster than fixed padding; batch order shuffled each epoch)")
    ap.add_argument("--augment-pseudo", default=None, help="dev_pseudo.jsonl: LLM-labeled dev paragraphs added with weight --pseudo-weight")
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--out", default="results/xlmr_en")
    args = ap.parse_args()

    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[st1] device={device} model={args.model}")

    paras = load_en(HERE)
    train, val, val_docs = doc_stratified_split(paras)
    train_weights = [1.0] * len(train)
    if args.augment_pseudo:
        from ct9_data import Paragraph
        pseudo_rows = [json.loads(l) for l in (HERE / args.augment_pseudo).read_text().splitlines() if l.strip()]
        pseudo_paras = [Paragraph(r["doc"], r["start"], r["end"], tuple(r["frames"]), r["text"]) for r in pseudo_rows if not r.get("error")]
        train = train + pseudo_paras
        train_weights += [args.pseudo_weight] * len(pseudo_paras)
        print(f"[st1] +pseudo={len(pseudo_paras)} (weight={args.pseudo_weight})")
    print(f"[st1] train={len(train)} val={len(val)} ({len(val_docs)} val docs)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(FRAMES14), problem_type="multi_label_classification"
    ).to(device)

    collate = make_collate_fn(tok)
    if args.bucket_by_length:
        lengths = [len(tok(p.text, truncation=True, max_length=args.max_len)["input_ids"]) for p in train]
        train_dl = DataLoader(ParaDataset(train, tok, args.max_len, train_weights),
                              batch_sampler=LengthBucketBatchSampler(lengths, args.batch, shuffle=True),
                              collate_fn=collate)
    else:
        train_dl = DataLoader(ParaDataset(train, tok, args.max_len, train_weights), batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(ParaDataset(val, tok, args.max_len), batch_size=args.batch * 2, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    # class imbalance: upweight rare frames (sqrt-inverse frequency, capped) so BCE
    # does not collapse to all-zero predictions under a 0.5 threshold
    frame_ct = Counter(f for p in train for f in p.frames)
    weights = torch.tensor([min(8.0, (len(train) / max(1, frame_ct.get(f, 1))) ** 0.5) for f in FRAMES14])
    print("[st1] pos_weight:", {f: round(w, 2) for f, w in zip(FRAMES14, weights.tolist())})
    bce = WeightedBCE(pos_weight=weights.to(device))

    best = {"f1": -math.inf, "epoch": -1}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, batch in enumerate(train_dl, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = bce(logits, batch["labels"], batch["weight"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        # eval
        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**{k: v for k, v in batch.items() if k != "weight"}).logits
                all_logits.append(logits.cpu())
                all_labels.append(batch["labels"].cpu())
        p, r, f = micro_f1_from_logits(torch.cat(all_logits), torch.cat(all_labels), args.thresh)
        history.append({"epoch": ep, "train_loss": running / len(train_dl), "val_micro_f1": f, "val_p": p, "val_r": r, "secs": round(time.time() - t0)})
        print(f"[st1] epoch {ep}: loss={running / len(train_dl):.4f} val_micro_f1={f:.4f} (P={p:.3f} R={r:.3f}) {history[-1]['secs']}s")
        # Save checkpoint ONLY when val F1 strictly improves (best checkpoint = eval target)
        prev_best = best["f1"]
        def _save_best():
            model.save_pretrained(out)
            tok.save_pretrained(out)
        best["f1"] = save_if_best(f, prev_best, _save_best)
        if best["f1"] > prev_best:
            best["epoch"] = ep
    finalize_training(out, model_name=args.model, langs=["EN"], best=best,
                      threshold=args.thresh, history=history)
    print(f"[st1] BEST val_micro_f1={best['f1']:.4f} @ epoch {best['epoch']} -> {out}")


if __name__ == "__main__":
    main()
