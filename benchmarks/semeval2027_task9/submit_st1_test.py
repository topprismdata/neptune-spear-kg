#!/usr/bin/env python3
"""Generate a Task 9 ST1 test submission from a trained XLM-R checkpoint.

Input:  participant TSV (`doc \t ann_start \t ann_end`, CRLF) + raw documents.
Output: ground-truth-layout TSV `doc \t start \t end \t frames(+joined)` (CRLF),
        unframed paragraphs omitted (matches subtask-1-annotations.txt layout).

Per-language thresholds are the sweep-verified values from
results/threshold_sweep_distill3_*.log (d3, training_meta-validated).

Usage:
  python3 submit_st1_test.py --lang EN --test-file <participant.tsv> \
      --raw-dir <raw-documents-dir> --out submission_EN.tsv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, Paragraph, load_raw_documents  # noqa: E402
from train_st1 import ParaDataset, LABEL2I, make_collate_fn  # noqa: E402
from pseudo_label_dev import recover_offsets  # noqa: E402

BEST_T = {"EN": 0.50, "BG": 0.55, "PT": 0.55, "RU": 0.55}
I2LABEL = {v: k for k, v in LABEL2I.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=list(BEST_T))
    ap.add_argument("--model-dir", default="results/xlmr_multi_distill3",
                    help="one checkpoint dir, or comma-separated dirs to average probabilities (ensemble)")
    ap.add_argument("--test-file", required=True, help="participant TSV: doc, ann_start, ann_end")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="override BEST_T for lang")
    ap.add_argument("--no-recover", action="store_true",
                    help="test TSV already has raw offsets (training-layout); skip the +2/paragraph recovery")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--llm-preds", default=None,
                    help="LLM zero-shot ckpt from llm_zeroshot_test.py -> union fusion (LLM ∪ XLM-R). "
                         "Val-verified gain: EN +0.012 · PT +0.014 · RU +0.031; BG is negative (do not fuse).")
    args = ap.parse_args()

    llm_preds = None
    if args.llm_preds:
        recs = json.loads(Path(args.llm_preds).read_text())
        llm_preds = {int(r["id"]): set(r["pred"]) for r in recs}
        print(f"[submit] fusion=union with {len(llm_preds)} LLM preds from {args.llm_preds}", flush=True)

    thresh = args.threshold if args.threshold is not None else BEST_T[args.lang]
    if args.no_recover:
        rows = []
        for line in Path(args.test_file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc, s, e = line.split("\t")[:3]
            rows.append({"doc": doc, "ann_start": int(s), "ann_end": int(e), "start": int(s), "end": int(e)})
    else:
        rows = recover_offsets(Path(args.test_file))
    docs = load_raw_documents(args.raw_dir)
    missing = [r for r in rows if r["doc"] not in docs]
    if missing:
        print(f"[submit] WARNING {len(missing)} docs not found in raw dir", flush=True)
    n_clamped = 0
    for r in rows:
        raw = docs.get(r["doc"], "")
        if raw and r["end"] > len(raw):
            r["end"] = len(raw)
            n_clamped += 1
        if raw and r["start"] >= r["end"]:
            r["start"] = max(0, r["end"] - 1)
            n_clamped += 1
    if n_clamped:
        print(f"[submit] clamped {n_clamped} rows to doc bounds (tail-paragraph overshoot)", flush=True)
    for r in rows:
        raw = docs.get(r["doc"], "")
        r["text"] = raw[r["start"]:r["end"]].strip()
    empty = [r for r in rows if len(r["text"]) < 20]
    if empty:
        print(f"[submit] WARNING {len(empty)} paragraphs with short/empty text", flush=True)

    paras = [Paragraph(r["doc"], r["start"], r["end"], (), r["text"]) for r in rows]
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model_dirs = [d.strip() for d in str(args.model_dir).split(",") if d.strip()]
    tok = AutoTokenizer.from_pretrained(model_dirs[0])
    dl = DataLoader(ParaDataset(paras, tok, 256), batch_size=args.batch, collate_fn=make_collate_fn(tok))
    probs_sum = None
    for md in model_dirs:
        model = AutoModelForSequenceClassification.from_pretrained(
            md, num_labels=14, problem_type="multi_label_classification").to(device).eval()
        all_logits = []
        with torch.no_grad():
            for b in dl:
                b = {k: v.to(device) for k, v in b.items()}
                all_logits.append(model(**{k: v for k, v in b.items() if k != "weight"}).logits.cpu())
        p_md = torch.sigmoid(torch.cat(all_logits))
        probs_sum = p_md if probs_sum is None else probs_sum + p_md
        meta_path = Path(md) / "training_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        print(f"[submit] model={md} lang={args.lang} "
              f"(meta: best_epoch={meta.get('best', {}).get('epoch')}, f1={meta.get('best', {}).get('f1')})", flush=True)
    probs = probs_sum / len(model_dirs)
    print(f"[submit] ensemble of {len(model_dirs)} models, t={thresh}", flush=True)

    # Official ST1 layout (same as subtask-1-annotations.txt, checked against the
    # official scorer scorer-subtask-1.py): ONE ROW PER PARTICIPANT PARAGRAPH,
    # frames are SEPARATE TAB COLUMNS (doc\tstart\tend\tframe1\tframe2...), a
    # paragraph with no frame keeps its row with an EMPTY frame list
    # (doc\tstart\tend\t), offsets echoed exactly as given in the participant
    # file (gold annotations use the same convention -> scorer keys match).
    n_written = 0
    with open(args.out, "w", newline="") as fh:
        for row_i, (r, pv) in enumerate(zip(rows, probs)):
            label_set = {I2LABEL[j] for j, p in enumerate(pv.tolist()) if p >= thresh}
            if llm_preds is not None and row_i in llm_preds:
                label_set |= llm_preds[row_i]
            labels = [f for f in FRAMES14 if f in label_set]  # canonical order
            fh.write(f"{r['doc']}\t{r['ann_start']}\t{r['ann_end']}\t" + "\t".join(labels) + "\r\n")
            n_written += 1
    print(f"[submit] DONE wrote {n_written}/{len(rows)} rows (all paragraphs; NONE = empty frame cell) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
