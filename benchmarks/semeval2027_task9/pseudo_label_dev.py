#!/usr/bin/env python3
"""LLM pseudo-labeling of the dev paragraphs for distillation.

Dev `subtask-1-participant.txt` gives doc/start/end (annotation offsets, no text,
no labels). Annotation offsets are +2 per preceding paragraph break vs raw txt
(`\\r\\n\\r\\n` vs `\\n\\n`); we recover true offsets, slice text, and ask the LLM
for frames. Output: results/dev_pseudo.jsonl  {"doc","start","end","text","frames"}
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_raw_documents  # noqa: E402
from llm_zeroshot import call_llm, parse_frames  # noqa: E402

HERE = Path(__file__).resolve().parent


def recover_offsets(participant_path: Path) -> list[dict]:
    """Return [{doc, start, end}] with true (raw-txt) offsets.

    Per paragraph before this one inside the same doc, the annotation counted
    2 extra chars, so true_start = ann_start - 2 * breaks_before.
    """
    rows = []
    for line in participant_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc, s, e = line.split("\t")[:3]
        rows.append({"doc": doc, "ann_start": int(s), "ann_end": int(e)})
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    out = []
    for doc, rs in by_doc.items():
        rs.sort(key=lambda r: r["ann_start"])
        for i, r in enumerate(rs):
            shift = 2 * i
            r["start"] = max(0, r["ann_start"] - shift)
            r["end"] = r["start"] + (r["ann_end"] - r["ann_start"])
            out.append(r)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="EN", choices=["EN", "BG", "PT", "RU"])
    ap.add_argument("--ckpt", default=None, help="output jsonl (default results/dev_pseudo_<lang>.jsonl)")
    args = ap.parse_args()
    env = {}
    with open(HERE.parent.parent / ".env") as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    model, base_url, api_key = env["ONSO_FORECAST_MODEL"], env["ONSO_LLM_BASE_URL"], env["ONSO_LLM_API_KEY"]

    base = "5_dev-russian-release/RU" if args.lang == "RU" else f"3_dev-set-nov-release/{args.lang}"
    dev_dir = HERE / "data/full-data" / base
    docs = load_raw_documents(dev_dir / "raw-documents")
    rows = recover_offsets(dev_dir / "subtask-1-participant.txt")
    # slice text + clean edges
    bad = 0
    for r in rows:
        raw = docs.get(r["doc"], "")
        text = raw[r["start"]:r["end"]].strip()
        if len(text) < 20:
            bad += 1
        r["text"] = text
    print(f"[dev] paragraphs={len(rows)} docs={len({r['doc'] for r in rows})} suspicious={bad}")

    ckpt = HERE / (args.ckpt or f"results/dev_pseudo_{args.lang}.jsonl")
    done_docs = set()
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done_docs.add(rec["doc"] + ":" + str(rec["start"]))
    todo = [r for r in rows if r["text"] and len(r["text"]) >= 20 and (r["doc"] + ":" + str(r["start"])) not in done_docs]
    print(f"[dev] todo={len(todo)} (resuming {len(rows) - len(todo)})")

    def work(r):
        for attempt in range(3):
            try:
                reply = call_llm(r["text"], model, base_url, api_key, None)
                frames = sorted(parse_frames(reply))
                return {"doc": r["doc"], "start": r["start"], "end": r["end"],
                        "text": r["text"][:800], "frames": frames}
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return {"doc": r["doc"], "start": r["start"], "end": r["end"],
                            "text": r["text"][:800], "frames": [], "error": str(e)[:120]}
                # error rows are NOT treated as done on resume (see ckpt filter above)
                time.sleep(4 * (attempt + 1))

    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=3) as ex, open(ckpt, "a") as fh:
        for rec in ex.map(work, todo):
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n % 50 == 0:
                fh.flush()
                print(f"[dev-{args.lang}] {n}/{len(todo)} ({n / (time.time() - t0) * 60:.1f}/min)")
    err = sum(1 for line in ckpt.read_text().splitlines() if line.strip() and '"error"' in line)
    print(f"[dev] DONE total={len(rows)} errors={err}")


if __name__ == "__main__":
    main()
