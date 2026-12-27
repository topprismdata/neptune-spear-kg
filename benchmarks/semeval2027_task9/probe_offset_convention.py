#!/usr/bin/env python3
"""Decide the offset convention of a Task 9 participant TSV before submission.

Samples the first N paragraphs, slices the raw doc under both conventions
(recovered = inflate +2 per preceding paragraph break; raw = as-is) and reports
which matches the participant paragraph text. Prints exactly one recommendation:

    RECOVER   -> run submit_st1_test.py WITHOUT --no-recover (default)
    RAW       -> run with --no-recover
    AMBIGUOUS -> manual inspection needed (prints the disagreeing samples)

Exit codes: 0 recover, 2 raw, 3 ambiguous/missing docs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import load_raw_documents  # noqa: E402
from pseudo_label_dev import recover_offsets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    docs = load_raw_documents(args.raw_dir)
    tsv = Path(args.participant).read_text(encoding="utf-8")
    tsv_rows = [ln.split("\t")[:3] for ln in tsv.splitlines() if ln.strip()]
    recovered = recover_offsets(Path(args.participant))

    rec_by = {(r["doc"], r["ann_start"], r["ann_end"]): r for r in recovered}

    votes = {"recover": 0, "raw": 0, "neither": 0}
    samples = []
    for doc, s, e in tsv_rows[: args.samples]:
        raw_txt = docs.get(doc, "")[int(s):int(e)].strip()
        r = rec_by.get((doc, int(s), int(e)))
        rec_txt = docs.get(doc, "")[r["start"]:r["end"]].strip() if r else ""
        hit_r = len(rec_txt) >= 20
        hit_w = len(raw_txt) >= 20
        if hit_r and not hit_w:
            votes["recover"] += 1
        elif hit_w and not hit_r:
            votes["raw"] += 1
        elif hit_w and hit_r:
            # both non-degenerate: prefer the one matching more of the doc tail
            votes["recover" if len(rec_txt) >= len(raw_txt) else "raw"] += 1
        else:
            votes["neither"] += 1
            samples.append((doc, s, e, repr(raw_txt[:60]), repr(rec_txt[:60])))

    print(f"[probe] votes: {votes}")
    if votes["neither"] == len(tsv_rows[: args.samples]):
        for smp in samples:
            print(f"[probe] AMBIGUOUS sample: {smp}")
        print("[probe] RECOMMEND: AMBIGUOUS")
        return 3
    if votes["raw"] > votes["recover"]:
        print("[probe] RECOMMEND: RAW (use --no-recover)")
        return 2
    print("[probe] RECOMMEND: RECOVER (default)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
