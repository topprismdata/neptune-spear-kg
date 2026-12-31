#!/usr/bin/env python3
"""LLM zero-shot scorer for Task 9 ST1 (EN): mini-ablation sample.

Stratified sample of 300 training paragraphs -> DeepSeek-Flash zero-shot
multi-label frame detection -> micro-F1 vs gold, compared to prior-sample
baseline on the SAME sample. Checkpointed; safe to re-run (skips done items).

Usage: python3 llm_zeroshot.py [--n 300] [--effort none|low|high] [--concurrency 3]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_annotations, load_lang_annotations  # noqa: E402
from ct9_metrics import format_report, multilabel_scores  # noqa: E402
from ct9_data import to_multilabel  # noqa: E402
from llm_ckpt import load_done_ckpt  # noqa: E402
from train_st1 import doc_stratified_split  # noqa: E402

HERE = Path(__file__).resolve().parent


def stratified_sample(paras, n: int, seed: int = 7):
    by = {}
    for i, p in enumerate(paras):
        key = "+".join(p.frames) if p.frames else "NONE"
        by.setdefault(key, []).append(i)
    rng = random.Random(seed)
    picks: list[int] = []
    keys = sorted(by)
    quota = {k: max(1, round(len(by[k]) / len(paras) * n)) for k in keys}
    while sum(quota.values()) > n:  # trim largest quotas
        top = max(quota, key=lambda k: quota[k])
        quota[top] -= 1
    for k in keys:
        idx = by[k][:]
        rng.shuffle(idx)
        picks.extend(idx[: quota[k]])
    rng.shuffle(picks)
    return picks[:n]


PROMPT = """You are a news-framing analyst. Classify which framing(s) this paragraph expresses.

The 14 possible framings:
{frames}

Rules:
- Return ONLY a JSON array of framing names, e.g. ["Economic"] or ["Health_and_safety", "Crime_and_punishment"] or [] if no framing applies.
- 0 to 2 framings maximum.
- Choose framings explicitly present in the text, not implied.

Paragraph:
\"\"\"{text}\"\"\"

JSON array:"""


def call_llm(text: str, model: str, base_url: str, api_key: str, effort: str | None, timeout: int = 120) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            frames="\n".join(FRAMES14), text=text[:1200])}],
        "temperature": 0.0,
        "max_tokens": 1500,
    }
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def parse_frames(reply: str) -> frozenset:
    reply = reply.strip()
    i, j = reply.find("["), reply.rfind("]")
    if i >= 0 and j > i:
        try:
            arr = json.loads(reply[i:j + 1])
            valid = {f for f in arr if f in set(FRAMES14)}
            return frozenset(valid)
        except json.JSONDecodeError:
            pass
    found = {f for f in FRAMES14 if f in reply}
    return frozenset(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--effort", default=None, help="reasoning_effort: none|low|high (default: platform default)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--tag", default="ds-flash")
    ap.add_argument("--lang", default="EN", choices=["EN", "BG", "PT", "RU"],
                    help="language (EN default). Multi-language uses load_lang_annotations")
    ap.add_argument("--val-only", action="store_true",
                    help="score only the doc-stratified val split (seed 7) — same ids as eval_thresholds.py for fusion")
    args = ap.parse_args()

    env = {}
    with open(HERE.parent.parent / ".env") as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    model, base_url, api_key = env["ONSO_FORECAST_MODEL"], env["ONSO_LLM_BASE_URL"], env["ONSO_LLM_API_KEY"]
    effort_tag = args.effort or "default"
    lang = args.lang.upper()
    if args.val_only:
        ckpt_path = HERE / f"results/llm_zeroshot_{args.tag}_effort-{effort_tag}_lang{lang}_val.json"
    elif lang != "EN":
        ckpt_path = HERE / f"results/llm_zeroshot_{args.tag}_effort-{effort_tag}_lang{lang}_n{args.n}.json"
    else:
        ckpt_path = HERE / f"results/llm_zeroshot_{args.tag}_effort-{effort_tag}_n{args.n}.json"
    ckpt_path.parent.mkdir(exist_ok=True)
    done: dict[str, list] = load_done_ckpt(ckpt_path)

    if lang == "EN":
        final = HERE / "data/full-data/6_training-final-training-data/EN"
        paras = load_annotations(final / "subtask-1-annotations-with-paragraphs.txt")
    else:
        paras = load_lang_annotations(HERE, lang)
    if args.val_only:
        _, val, _ = doc_stratified_split(paras)
        val_ids = {id(p) for p in val}
        picks = [i for i, p in enumerate(paras) if id(p) in val_ids]
    else:
        picks = stratified_sample(paras, args.n)
    todo = [i for i in picks if str(i) not in done]
    print(f"[llm] lang={lang} val_only={args.val_only} sample={len(picks)} done={len(done)} todo={len(todo)} model={model} effort={effort_tag}")

    def work(i: int):
        p = paras[i]
        for attempt in range(3):
            try:
                reply = call_llm(p.text, model, base_url, api_key, args.effort)
                return {"id": str(i), "gold": sorted(p.frames), "pred": sorted(parse_frames(reply)), "raw": reply[:200]}
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return {"id": str(i), "gold": sorted(p.frames), "pred": [], "raw": f"ERROR: {e}"}
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for k, rec in enumerate(ex.map(work, todo), 1):
            done[rec["id"]] = rec
            if k % 25 == 0 or k == len(todo):
                ckpt_path.write_text(json.dumps(list(done.values()), indent=1))
                rate = k / (time.time() - t0) * 60
                print(f"[llm] {k}/{len(todo)} ({rate:.1f}/min)")

    ids = [str(i) for i in picks]
    gold = [frozenset(done[i]["gold"]) for i in ids if i in done]
    pred = [frozenset(done[i]["pred"]) for i in ids if i in done]
    s = multilabel_scores(gold, pred)
    # prior-sample baseline on the SAME sample
    rng = random.Random(7)
    n = len(ids)
    marginal = Counter(f for p in paras for f in p.frames)
    probs = {f: c / n for f, c in marginal.items()}
    base_pred = []
    for _ in range(n):
        labs = {f for f, p in probs.items() if rng.random() < p}
        base_pred.append(frozenset(labs))
    s_base = multilabel_scores(gold, base_pred)
    report = {"llm": s, "baseline_prior_sample": s_base, "n": len(ids),
              "error_rate": sum(1 for i in ids if done[i]["raw"].startswith("ERROR")) / len(ids)}
    (ckpt_path.parent / (ckpt_path.stem + "_scores.json")).write_text(json.dumps(report, indent=1))
    print(format_report(s, f"LLM zero-shot ({args.tag}, effort={effort_tag}, n={len(ids)})"))
    print(f"baseline prior-sample micro-F1: {s_base['micro_f1']:.4f}")
    print(f"LLM error rate: {report['error_rate']:.1%}")


if __name__ == "__main__":
    main()
