#!/usr/bin/env python3
"""Validate a Task 9 ST1 submission TSV against the official ground-truth layout.

Checks (all hard errors, exit 1 on any):
  1. Exactly 4 tab-separated columns per line; CRLF line endings.
  2. doc id present in the participant file's doc set.
  3. start/end are ints, 0 <= start < end <= len(raw doc) (when --raw-dir given).
  4. Frames: '+'-joined, each in the 14-label vocab, no duplicates, sorted.
  5. No 'NONE' / empty frame cells (unframed paragraphs must be omitted).

Usage:
  python3 validate_st1_submission.py --submission sub.tsv \
      --participant participant.txt [--raw-dir raw-documents]

Exit 0 = clean. Prints per-check PASS/FAIL lines.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_st1 import LABEL2I  # noqa: E402
from ct9_data import load_raw_documents  # noqa: E402

VOCAB = set(LABEL2I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args()

    fails: list[str] = []

    pdoc = Path(args.participant).read_text(encoding="utf-8")
    part_docs = {line.split("\t")[0] for line in pdoc.splitlines() if line.strip()}

    docs = load_raw_documents(args.raw_dir) if args.raw_dir else {}

    raw = Path(args.submission).read_bytes()
    if b"\r\n" not in raw:
        fails.append("no CRLF line endings found")
    lines = raw.decode("utf-8").split("\r\n")
    if lines and lines[-1] == "":
        lines.pop()

    n_frame_bad = n_doc_bad = n_off_bad = 0
    for i, line in enumerate(lines, 1):
        cols = line.split("\t")
        if len(cols) != 4:
            fails.append(f"line {i}: expected 4 columns, got {len(cols)}")
            continue
        doc, s, e, frames = cols
        if doc not in part_docs:
            n_doc_bad += 1
        try:
            si, ei = int(s), int(e)
            if si < 0 or si >= ei:
                n_off_bad += 1
            elif doc in docs and ei > len(docs[doc]):
                n_off_bad += 1
        except ValueError:
            n_off_bad += 1
        if not frames or frames.upper() == "NONE":
            fails.append(f"line {i}: empty/NONE frame cell (unframed rows must be omitted)")
            continue
        fl = frames.split("+")
        if any(f not in VOCAB for f in fl):
            n_frame_bad += 1
        if len(fl) != len(set(fl)) or fl != sorted(fl):
            fails.append(f"line {i}: frames not deduped/sorted: {frames}")

    if n_doc_bad:
        fails.append(f"{n_doc_bad} rows reference docs absent from participant file")
    if n_off_bad:
        fails.append(f"{n_off_bad} rows with bad/_out-of-range offsets")
    if n_frame_bad:
        fails.append(f"{n_frame_bad} rows with unknown frame names")

    print(f"[validate] rows={len(lines)} docs_in_participant={len(part_docs)}")
    for f in fails:
        print(f"[validate] FAIL {f}")
    if fails:
        print("[validate] RESULT: FAIL")
        return 1
    print("[validate] RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
