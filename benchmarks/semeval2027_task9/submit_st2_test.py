#!/usr/bin/env python3
"""Subtask 2 (Framing in Images) submission generator + validator.

Official format (starting-kit scorer-subtask-2.py):
    image_file_name \t frame1 \t frame2 ...    (one row per image; empty list = None)

Usage:
  python3 submit_st2_test.py --predictions results/preds_test.json \
      --participant data/.../subtask-2a-participant.txt --out sub.tsv --zip sub.zip
  python3 submit_st2_test.py --validate sub.tsv --participant <participant.txt>

--predictions accepts either a list of {"image": "...", "pred": ["Political", ...]}
or a list of checkpoint records {"image": ..., "pred": ...} (LLM checkpoint shape).
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct2_data import FRAMES14, load_participant  # noqa: E402

FRAME_SET = frozenset(FRAMES14)
DEFAULT_INNER = "subtask_2_best_prediction.txt"


def parse_submission(path: str | Path) -> list[tuple[str, list[str]]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split("\t")]
        rows.append((fields[0], [f for f in fields[1:] if f]))
    return rows


def validate(rows: list[tuple[str, list[str]]], participant: list[str]) -> list[str]:
    errs = []
    names = [r[0] for r in rows]
    if len(set(names)) != len(names):
        dups = sorted({n for n in names if names.count(n) > 1})
        errs.append(f"duplicate image names: {dups[:5]}")
    missing = sorted(set(participant) - set(names))
    extra = sorted(set(names) - set(participant))
    if missing:
        errs.append(f"missing {len(missing)} participant images, e.g. {missing[:5]}")
    if extra:
        errs.append(f"{len(extra)} unknown image names, e.g. {extra[:5]}")
    bad = [(n, f) for n, fs in rows for f in fs if f not in FRAME_SET]
    if bad:
        errs.append(f"{len(bad)} invalid frame names, e.g. {bad[:5]}")
    for n, fs in rows:
        if len(fs) != len(set(fs)):
            errs.append(f"duplicate frames on row {n}: {fs}")
    return errs


def load_predictions(path: str | Path) -> dict[str, list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for r in data:
        if "image" in r and "pred" in r:
            out[r["image"]] = sorted(f for f in r["pred"] if f in FRAME_SET)
        elif "file_name" in r:
            out[r["file_name"]] = sorted(r.get("frames", []))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions")
    ap.add_argument("--participant", required=True, help="official participant file (image names)")
    ap.add_argument("--out")
    ap.add_argument("--zip", dest="zip_path")
    ap.add_argument("--inner-name", default=DEFAULT_INNER)
    ap.add_argument("--validate", default=None, help="validate an existing TSV instead")
    args = ap.parse_args()

    participant = load_participant(args.participant)

    if args.validate:
        rows = parse_submission(args.validate)
        errs = validate(rows, participant)
        if errs:
            print("INVALID:")
            for e in errs:
                print(" -", e)
            sys.exit(1)
        print(f"VALID ({len(rows)} rows)")
        return

    if not args.predictions:
        ap.error("--predictions is required unless --validate is used")
    preds = load_predictions(args.predictions)
    rows = [(img, preds.get(img, [])) for img in participant]
    errs = validate(rows, participant)
    if errs:
        print("INVALID:")
        for e in errs:
            print(" -", e)
        sys.exit(1)

    out = Path(args.out or "subtask_2_test_prediction.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for img, frames in rows:
            fh.write("\t".join([img] + frames) + "\n")
    n_none = sum(1 for _, fs in rows if not fs)
    print(f"wrote {out} ({len(rows)} rows, {n_none} empty= None)")

    if args.zip_path:
        zp = Path(args.zip_path)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(out, arcname=args.inner_name)
        print(f"wrote {zp} (inner: {args.inner_name})")


if __name__ == "__main__":
    main()
