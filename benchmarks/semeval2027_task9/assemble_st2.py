#!/usr/bin/env python3
"""Assemble Subtask 2 (Framing in Images) predictions from LLM checkpoint files.

Rule (validated on the 39-image val split):
  * majority vote over the voters: a frame is kept if >= --need voters predict it
    (the empty list counts as the None class, so a majority of "no frame" yields []);
  * an image where ANY voter is an ERROR record (e.g. HTTP 422 content moderation)
    is filled with the --fill file's prediction for that image;
  * output is a list of {"image", "pred"} sorted by frame name.

Usage:
  python3 assemble_st2.py --voters results/a.json results/b.json results/c.json \
      --fill results/f.json --need 2 --out results/preds_st2a_dev_x.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _is_err(rec: dict) -> bool:
    return str(rec.get("raw", "")).startswith("ERROR")


def _load(path: str | Path) -> dict[str, dict]:
    return {r["image"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))}


def assemble(voters: list[dict[str, dict]], fill: dict[str, dict] | None, need: int = 2) -> list[dict]:
    images = sorted(set.intersection(*(set(v) for v in voters)))
    if not images:
        raise ValueError("voters share no image ids")
    out = []
    for img in images:
        recs = [v[img] for v in voters]
        if any(_is_err(r) for r in recs):
            if fill is None or img not in fill:
                raise ValueError(f"image {img} has an ERROR voter and no --fill prediction")
            out.append({"image": img, "pred": sorted(fill[img]["pred"])})
            continue
        cnt: Counter = Counter()
        for r in recs:
            for f in (r["pred"] or ["None"]):
                cnt[f] += 1
        frames = sorted(f for f, n in cnt.items() if n >= need and f != "None")
        out.append({"image": img, "pred": frames})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voters", nargs="+", required=True, help="LLM checkpoint json files")
    ap.add_argument("--fill", default=None, help="prediction file used when a voter is an ERROR record")
    ap.add_argument("--need", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    voters = [_load(p) for p in args.voters]
    fill = _load(args.fill) if args.fill else None
    preds = assemble(voters, fill, args.need)
    Path(args.out).write_text(json.dumps(preds, ensure_ascii=False, indent=1), encoding="utf-8")
    n_none = sum(1 for p in preds if not p["pred"])
    print(f"wrote {args.out} ({len(preds)} images, {n_none} None)")


if __name__ == "__main__":
    main()
