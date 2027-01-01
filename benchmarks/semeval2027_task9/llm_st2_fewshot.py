#!/usr/bin/env python3
"""Subtask 2 (Framing in Images) VLM few-shot: DeepSeek-Flash with image input.

Extends the zero-shot v2 prompt with (a) one-line glosses of the 14 frames and
(b) labelled train-image examples (multi-turn: user image -> assistant JSON).
Examples are drawn from the TRAIN split only (never the val docs).

Usage: python3 llm_st2_fewshot.py [--split val|all] [--effort none|low|high]
                                  [--dev 2a|2b] [--concurrency 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct2_data import (  # noqa: E402
    FRAMES14,
    load_dev_participant,
    load_st1_text_frames,
    load_st2_train,
    split_by_doc,
    text_ctx_block,
)
from ct2_metrics import micro_macro_f1  # noqa: E402
from llm_ckpt import load_done_ckpt  # noqa: E402
from llm_st2_zeroshot import encode_image, parse_frames  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/full-data"

FRAME_GLOSSES = """- Economic: costs, benefits, financial implications, markets, jobs, trade.
- Capacity_and_resources: availability/lack of physical, human or financial resources; numbers of people, money, places.
- Morality: right vs wrong, ethics, moral condemnation, human suffering judged morally, religious values.
- Fairness_and_equality: justice, fairness, discrimination, equal treatment, unequal distribution of rights or opportunities.
- Legality_Constitutionality_and_jurisprudence: law, legality, courts, legal procedures, rights, constitutionality.
- Policy_prescription_and_evaluation: proposals, recommendations, plans; evaluation/criticism of whether a policy is working.
- Crime_and_punishment: crime, arrests, investigations, prosecutions, trials, sentencing, crime rates.
- Security_and_defense: military, threats to safety/sovereignty, borders, conflict, defense, protection.
- Health_and_safety: public health, disease, injuries, accidents, safety measures, health care.
- Quality_of_life: effects on daily life, well-being, living conditions, children/families, community life, lifestyle.
- Cultural_identity: culture, traditions, language, identity, values, customs, heritage.
- Public_opinion: polls, public reactions, protests, demonstrations, media sentiment, public debate.
- Political: parties, politicians, elections, governments, political decisions and processes.
- External_regulation_and_reputation: actions/reports of international organizations and foreign governments; international standing, image, reputation."""

# Labelled train-split examples (verified labels from subtask-2-annotations.txt, EN).
FEWSHOT5 = [
    ("EN_D_TRAIN_188.jpg", ["Political"]),
    ("EN_M_TRAIN_12.jpg", ["Security_and_defense"]),
    ("EN_D_TRAIN_196.jpg", []),
    ("EN_M_TRAIN_42.jpg", ["Health_and_safety", "Quality_of_life"]),
    ("EN_M_TRAIN_20.jpg", ["Morality"]),
]
# v4a: add rare-class coverage (Crime, Economic, Cultural_identity, Political+Public_opinion).
FEWSHOT9 = FEWSHOT5 + [
    ("EN_D_TRAIN_277.jpg", ["Crime_and_punishment"]),
    ("EN_M_TRAIN_52.jpg", ["Economic"]),
    ("EN_M_TRAIN_1.webp", ["Cultural_identity"]),
    ("EN_M_TRAIN_66.jpg", ["Political", "Public_opinion"]),
]

# variant -> (examples, glosses?, example article text?)
VARIANTS = {
    "v3fs": (FEWSHOT5, True, True),
    "v4a": (FEWSHOT9, True, True),
    "v4b": (FEWSHOT5, False, True),
    "v4c": (FEWSHOT5, True, False),
}

INSTRUCTION_HEAD = """You are a news-framing analyst. A news article text and its accompanying image are given.
Classify which framing(s) the IMAGE conveys (not the text).
"""

FRAMES_GLOSS_HEAD = """
The 14 possible framings and their meanings:
{frames}
"""

FRAMES_PLAIN_HEAD = """
The 14 possible framings (use only these exact names):
{frames_plain}
"""

TEXT_CTX_HEAD = """
{ctx}
"""

INSTRUCTION_TAIL = """
Rules:
- Return ONLY a JSON array of framing names from the list above, e.g. ["Political"] or ["Political", "Security_and_defense"] or [] if no framing applies.
- Default to ONE frame. Use two frames ONLY when the image strongly and clearly conveys both.
- If the image conveys no identifiable framing, return [].
- Use only the exact names from the list.

Some labelled examples follow."""


def _instruction(glosses: bool, text_ctx: str | None) -> str:
    s = INSTRUCTION_HEAD
    if glosses:
        s += FRAMES_GLOSS_HEAD.format(frames=FRAME_GLOSSES)
    else:
        s += FRAMES_PLAIN_HEAD.format(frames_plain=", ".join(FRAMES14))
    if text_ctx:
        s += TEXT_CTX_HEAD.format(ctx=text_ctx)
    return s + INSTRUCTION_TAIL


def build_messages(text: str, image_path: str, variant: str = "v3fs",
                   text_ctx: str | None = None) -> list[dict]:
    examples, glosses, use_example_text = VARIANTS.get(variant, VARIANTS["v3fs"])
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": _instruction(glosses, text_ctx)}]},
        {"role": "assistant", "content": "OK"},
    ]
    raw = DATA / "6_training-final-training-data/EN/raw-documents"
    for img, lab in examples:
        if use_example_text:
            ex_text_path = raw / (Path(img).stem + ".txt")
            ex_text = ex_text_path.read_text(encoding="utf-8", errors="ignore")[:1200] if ex_text_path.exists() else ""
            content = [
                {"type": "text", "text": f'Article text: """{ex_text}"""\nImage:'},
                {"type": "image_url", "image_url": {"url": encode_image(str(raw / img))}},
                {"type": "text", "text": "JSON array:"},
            ]
        else:
            content = [
                {"type": "image_url", "image_url": {"url": encode_image(str(raw / img))}},
                {"type": "text", "text": "JSON array:"},
            ]
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": json.dumps(lab, ensure_ascii=False)})
    msgs.append({
        "role": "user",
        "content": [
            {"type": "text", "text": f'Article text (for context):\n"""{text[:2500]}"""\nImage:'},
            {"type": "image_url", "image_url": {"url": encode_image(image_path)}},
            {"type": "text", "text": "JSON array:"},
        ],
    })
    return msgs


def call_vlm(text: str, image_path: str, model: str, base_url: str, api_key: str,
             effort: str | None, timeout: int = 240, variant: str = "v3fs",
             text_ctx: str | None = None) -> str:
    body = {
        "model": model,
        "messages": build_messages(text, image_path, variant=variant, text_ctx=text_ctx),
        "temperature": 0.0,
        "max_tokens": 1200,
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
    return d["choices"][0]["message"].get("content") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "all"], default="val")
    ap.add_argument("--effort", default=None, help="reasoning_effort: none|low|high (default: platform default)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="only first N items (0=all)")
    ap.add_argument("--tag", default="ds-flash")
    ap.add_argument("--dev", choices=["2a", "2b"], default=None, help="run on the dev participant list instead of the train split")
    ap.add_argument("--dev-root", default=None,
                    help="override directory for the dev/test release (participant txt + raw-documents)")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="v3fs")
    ap.add_argument("--text-ctx", action="store_true",
                    help="add gold text-framing context (Subtask 2b input) to the prompt")
    args = ap.parse_args()

    env = {}
    with open(HERE.parent.parent / ".env") as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    model, base_url, api_key = env["ONSO_FORECAST_MODEL"], env["ONSO_LLM_BASE_URL"], env["ONSO_LLM_API_KEY"]

    if args.dev:
        items = load_dev_participant("EN", args.dev, DATA, dev_dir=args.dev_root)
        split_name = f"dev{args.dev}"
    else:
        rows = load_st2_train("EN", DATA)
        train, val = split_by_doc(rows, val_frac=args.val_frac, seed=args.seed)
        items = val if args.split == "val" else rows
        split_name = args.split
    if args.limit:
        items = items[: args.limit]

    st1_tf = load_st1_text_frames("EN", DATA) if args.text_ctx else {}

    def ctx_for(r: dict) -> str | None:
        if not args.text_ctx:
            return None
        seq = r.get("text_frames_seq")
        if seq is None:  # train / val rows: use the ST1 train annotations of the same doc
            seq = st1_tf.get(r["doc"])
        return text_ctx_block(seq) if seq is not None else None

    effort_tag = args.effort or "default"
    v_tag = args.variant + ("tc" if args.text_ctx else "")
    ckpt_path = HERE / f"results/llm_st2_zeroshot_{args.tag}_{v_tag}_effort-{effort_tag}_{split_name}.json"
    ckpt_path.parent.mkdir(exist_ok=True)
    done: dict[str, dict] = load_done_ckpt(ckpt_path)
    todo = [r for r in items if r["image"] not in done]
    print(f"[st2-fs] items={len(items)} done={len(done)} todo={len(todo)} effort={effort_tag} "
          f"variant={args.variant}{'+tc' if args.text_ctx else ''} split={split_name}")

    def work(r: dict) -> dict:
        text = Path(r["text_path"]).read_text(encoding="utf-8", errors="ignore") if Path(r["text_path"]).exists() else ""
        for attempt in range(3):
            try:
                reply = call_vlm(text, r["image_path"], model, base_url, api_key, args.effort,
                                 variant=args.variant, text_ctx=ctx_for(r))
                return {"id": r["image"], "image": r["image"], "doc": r["doc"], "gold": sorted(r.get("frames", ())),
                        "pred": sorted(parse_frames(reply)), "raw": reply[:300]}
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return {"id": r["image"], "image": r["image"], "doc": r["doc"], "gold": sorted(r.get("frames", ())),
                            "pred": [], "raw": f"ERROR: {e}"}
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for k, rec in enumerate(ex.map(work, todo), 1):
            done[rec["image"]] = rec
            if k % 10 == 0 or k == len(todo):
                ckpt_path.write_text(json.dumps(list(done.values()), indent=1))
                print(f"[st2-fs] {k}/{len(todo)} ({k / (time.time() - t0) * 60:.1f}/min)")

    errs = sum(1 for r in items if r["image"] in done and done[r["image"]]["raw"].startswith("ERROR"))
    has_gold = any(r.get("frames") for r in items)  # dev participants ship no labels
    if has_gold:
        gold = [done[r["image"]]["gold"] for r in items if r["image"] in done]
        pred = [done[r["image"]]["pred"] for r in items if r["image"] in done]
        m = micro_macro_f1(pred, gold)
        report = {"split": split_name, "n": len(gold), "effort": effort_tag,
                  "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"],
                  "per_class": m["per_class"], "error_rate": errs / max(1, len(gold))}
        out = ckpt_path.with_name(ckpt_path.stem + "_scores.json")
        out.write_text(json.dumps(report, indent=1))
        print(f"micro-F1 {m['micro_f1']:.4f}  macro-F1 {m['macro_f1']:.4f}  errors {errs}")
    else:
        print(f"no gold for split={split_name} (dev participant) — errors {errs}/{len(done)}")


if __name__ == "__main__":
    main()
