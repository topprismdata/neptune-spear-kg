#!/usr/bin/env python3
"""Validate a Task 9 ST1 submission TSV against the official layout.

The official scorer (`data/starter-kit-v2/starter-kit-v2/subtask1/scorer-subtask-1.py`)
reads both gold and prediction with `_read_csv_input_file`:
  line  =  doc_id \t begin_span \t end_span \t frame1 \t frame2 ... \t frameN
  - frames are SEPARATE TAB COLUMNS (never joined by '+'),
  - an empty frame list (doc \t start \t end \t) means "None",
  - every paragraph is a row and the key set (doc, start, end) must equal gold's.

Checks (all hard errors, exit 1 on any):
  1. CRLF line endings (mirrors the gold annotation file).
  2. Each line has >= 3 columns; every non-empty field from column 4 on is a frame
     in the 14-label vocab; frames unique; no '+'-joined cells.
  3. Row key set == participant key set (all paragraphs present, no extras).
  4. start/end are ints, 0 <= start < end <= len(raw doc) (when --raw-dir given).

Usage:
  python3 validate_st1_submission.py --submission sub.tsv \
      --participant participant.txt [--raw-dir raw-documents]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAME_SET, load_raw_documents  # noqa: E402  (stdlib-only: no torch import)

VOCAB = set(FRAME_SET)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--raw-dir", default=None)
    args = ap.parse_args()

    fails: list[str] = []

    part_rows: list[tuple[str, int, int]] = []
    for line in Path(args.participant).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        part_rows.append((cols[0], int(cols[1]), int(cols[2])))
    part_keys = {(d, s, e) for d, s, e in part_rows}

    docs = load_raw_documents(args.raw_dir, newline="") if args.raw_dir else {}

    raw = Path(args.submission).read_bytes()
    if b"\r\n" not in raw:
        fails.append("no CRLF line endings found (gold uses CRLF)")
    lines = raw.decode("utf-8").split("\r\n")
    if lines and lines[-1] == "":
        lines.pop()

    seen: set[tuple[str, int, int]] = set()
    n_vocab_bad = n_off_bad = n_plus = 0
    for i, line in enumerate(lines, 1):
        cols = line.split("\t")
        if len(cols) < 3:
            fails.append(f"line {i}: need at least doc/start/end, got {len(cols)} columns")
            continue
        doc, s, e = cols[0], cols[1], cols[2]
        try:
            si, ei = int(s), int(e)
            if si < 0 or si >= ei:
                n_off_bad += 1
            elif doc in docs and ei > len(docs[doc]):
                n_off_bad += 1
        except ValueError:
            n_off_bad += 1
            si = ei = -1
        key = (doc, si, ei)
        if key in seen:
            fails.append(f"line {i}: duplicate row {key}")
        seen.add(key)
        frames = [f.strip() for f in cols[3:] if f.strip()]
        for f in frames:
            if "+" in f:
                n_plus += 1
            elif f not in VOCAB:
                n_vocab_bad += 1
        if len(frames) != len(set(frames)):
            fails.append(f"line {i}: duplicate frame in row: {frames}")

    missing = part_keys - seen
    extra = seen - part_keys
    if missing:
        fails.append(f"{len(missing)} participant paragraphs missing from submission "
                     f"(e.g. {sorted(missing)[0]}) — NONE rows must be kept with an empty frame cell")
    if extra:
        fails.append(f"{len(extra)} submission rows not in participant file (e.g. {sorted(extra)[0]})")
    if n_off_bad:
        fails.append(f"{n_off_bad} rows with bad/out-of-range offsets")
    if n_vocab_bad:
        fails.append(f"{n_vocab_bad} frames not in the 14-label vocab")
    if n_plus:
        fails.append(f"{n_plus} frames contain '+' (frames must be separate TAB columns, not joined)")

    print(f"[validate] rows={len(lines)} participant_rows={len(part_rows)}")
    for f in fails:
        print(f"[validate] FAIL {f}")
    if fails:
        print("[validate] RESULT: FAIL")
        return 1
    print("[validate] RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
