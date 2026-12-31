#!/usr/bin/env python3
"""LLM zero-shot predictions for Task 9 ST1 TEST paragraphs (input for union fusion).

Reads the official participant TSV + raw documents with the same extraction as
submit_st1_test.py (recover_offsets unless --no-recover; clamp to doc bounds),
calls DeepSeek-Flash with the same 14-frame prompt as llm_zeroshot.py, and writes
a checkpoint JSON list [{"id": row_index, "pred": [...], "raw": ...}] that
submit_st1_test.py consumes via --llm-preds for union fusion.

Fusion plan from the 2026-12-31 val experiment (union = LLM ∪ XLM-R@best_t):
  EN +0.012 · PT +0.014 · RU +0.031  → union fusion
  BG -0.020                          → BG stays XLM-R single-model (do not fuse)

Usage:
  python3 llm_zeroshot_test.py --lang EN --test-file <participant.tsv> \
      --raw-dir <raw-documents/> --out results/llm_zeroshot_test_EN.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ct9_data import load_raw_documents
from llm_ckpt import load_done_ckpt
from llm_zeroshot import call_llm, parse_frames
from pseudo_label_dev import recover_offsets

HERE = Path(__file__).resolve().parent


def load_test_rows(test_file: str, raw_dir: str, no_recover: bool) -> list[dict]:
    if no_recover:
        rows = []
        for line in Path(test_file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc, s, e = line.split("\t")[:3]
            rows.append({"doc": doc, "ann_start": int(s), "ann_end": int(e), "start": int(s), "end": int(e)})
    else:
        rows = recover_offsets(Path(test_file))
    docs = load_raw_documents(raw_dir)
    for r in rows:
        raw = docs.get(r["doc"], "")
        if raw and r["end"] > len(raw):
            r["end"] = len(raw)
        if raw and r["start"] >= r["end"]:
            r["start"] = max(0, r["end"] - 1)
        r["text"] = raw[r["start"]:r["end"]].strip()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["EN", "BG", "PT", "RU"])
    ap.add_argument("--test-file", required=True, help="participant TSV: doc, ann_start, ann_end")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", default=None, help="output ckpt json (default results/llm_zeroshot_test_<LANG>.json)")
    ap.add_argument("--no-recover", action="store_true")
    ap.add_argument("--effort", default=None, help="reasoning_effort: none|low|high (default: platform default)")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    env = {}
    with open(HERE.parent.parent / ".env") as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    model, base_url, api_key = env["ONSO_FORECAST_MODEL"], env["ONSO_LLM_BASE_URL"], env["ONSO_LLM_API_KEY"]
    effort_tag = args.effort or "default"

    rows = load_test_rows(args.test_file, args.raw_dir, args.no_recover)
    out_path = Path(args.out) if args.out else HERE / f"results/llm_zeroshot_test_{args.lang}_{effort_tag}.json"
    out_path.parent.mkdir(exist_ok=True)
    done: dict[str, list] = load_done_ckpt(out_path)
    todo = [i for i in range(len(rows)) if str(i) not in done]
    print(f"[llm-test] lang={args.lang} rows={len(rows)} done={len(done)} todo={len(todo)} model={model} effort={effort_tag}", flush=True)

    def work(i: int):
        p = rows[i]
        for attempt in range(3):
            try:
                reply = call_llm(p["text"], model, base_url, api_key, args.effort)
                return {"id": str(i), "pred": sorted(parse_frames(reply)), "raw": reply[:200]}
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return {"id": str(i), "pred": [], "raw": f"ERROR: {e}"}
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for k, rec in enumerate(ex.map(work, todo), 1):
            done[rec["id"]] = rec
            if k % 25 == 0 or k == len(todo):
                out_path.write_text(json.dumps(list(done.values()), indent=1))
                print(f"[llm-test] {k}/{len(todo)} ({k / (time.time() - t0) * 60:.1f}/min)", flush=True)
    if not todo:
        out_path.write_text(json.dumps(list(done.values()), indent=1))
    errs = sum(1 for r in done.values() if str(r.get("raw", "")).startswith("ERROR"))
    print(f"[llm-test] DONE rows={len(rows)} errors={errs} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
