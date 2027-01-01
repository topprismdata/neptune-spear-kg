#!/usr/bin/env python3
"""Subtask 2 (Framing in Images) VLM zero-shot: DeepSeek-Flash with image input.

Runs on a doc-level split of the EN training set (train 157 / val 39, seed 7).
Sends the article text + the image, asks for a JSON array of frames from the
14-frame taxonomy. Checkpointed, resumable.

Usage: python3 llm_st2_zeroshot.py [--split val|all] [--effort none|low|high]
"""
from __future__ import annotations

import argparse
import base64
import io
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
    text_frame_context,
)
from ct2_metrics import micro_macro_f1  # noqa: E402
from llm_ckpt import load_done_ckpt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/full-data"

PROMPT_V2 = """You are a news-framing analyst. A news article text and its accompanying image are given below.
Classify which framing(s) the IMAGE conveys (not the text).

The 14 possible framings:
{frames}

Rules:
- Return ONLY a JSON array of framing names from the list above, e.g. ["Political"] or ["Political", "Security_and_defense"] or [] if no framing applies.
- Default to ONE frame. Use two frames ONLY when the image strongly and clearly conveys both.
- If the image conveys no identifiable framing, return [].
- Use only the exact names from the list.
{ctx_block}
Article text (for context):
\"\"\"{text}\"\"\"

JSON array:"""

PROMPT = """You are a news-framing analyst. A news article text and its accompanying image are given below.
Classify which framing(s) the IMAGE conveys (not the text).

The 14 possible framings:
{frames}

Rules:
- Return ONLY a JSON array of framing names from the list above, e.g. ["Political"] or ["Political", "Security_and_defense"] or [] if no framing applies.
- 0 to 2 framings maximum.
- Use only the exact names from the list.
{ctx_block}
Article text (for context):
\"\"\"{text}\"\"\"

JSON array:"""


def encode_image(path: str) -> str:
    """Data URL for the image; convert anything unusual (webp etc.) to JPEG."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".jpg", ".jpeg", ".png"):
        mime = "image/jpeg" if suf in (".jpg", ".jpeg") else "image/png"
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    from PIL import Image  # local import: only needed for odd formats
    im = Image.open(p).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def call_vlm(text: str, image_path: str, model: str, base_url: str, api_key: str,
             effort: str | None, timeout: int = 180, variant: str = "v1",
             text_ctx: str | None = None) -> str:
    tpl = PROMPT_V2 if variant == "v2" else PROMPT
    ctx_block = ("\n" + text_ctx) if text_ctx else ""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": tpl.format(frames="\n".join(FRAMES14), text=text[:2500],
                                                ctx_block=ctx_block)},
            {"type": "image_url", "image_url": {"url": encode_image(image_path)}},
        ]}],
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


def parse_frames(reply: str) -> frozenset:
    reply = reply.strip()
    i, j = reply.find("["), reply.rfind("]")
    if i >= 0 and j > i:
        try:
            arr = json.loads(reply[i:j + 1])
            return frozenset(f for f in arr if f in set(FRAMES14))
        except json.JSONDecodeError:
            pass
    return frozenset(f for f in FRAMES14 if f in reply)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "all"], default="val")
    ap.add_argument("--effort", default=None, help="reasoning_effort: none|low|high (default: platform default)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="only first N items (0=all)")
    ap.add_argument("--tag", default="ds-flash")
    ap.add_argument("--variant", choices=["v1", "v2"], default="v1")
    ap.add_argument("--dev", choices=["2a", "2b"], default=None, help="run on the dev participant list instead of the train split")
    ap.add_argument("--dev-root", default=None,
                    help="override directory for the dev/test release (participant txt + raw-documents)")
    ap.add_argument("--text-ctx", action="store_true",
                    help="add gold text-framing context (Subtask 2b input) to the prompt")
    ap.add_argument("--ctx-json", default=None,
                    help="predicted paragraph-frame sequences JSON (st1_pred_ctx.py) -> "
                         "synthesised text-ctx (implies --text-ctx, ckpt suffix _pctx)")
    ap.add_argument("--ctx-mode", choices=["seq", "counts"], default="seq",
                    help="ctx-json only: full paragraph sequence or frame-counts only")
    args = ap.parse_args()
    if args.ctx_json:
        args.text_ctx = True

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

    pred_ctx: dict = {}
    if args.ctx_json:
        pred_ctx = json.loads(Path(args.ctx_json).read_text())
    st1_tf = load_st1_text_frames("EN", DATA) if (args.text_ctx and not args.ctx_json) else {}

    def ctx_for(r: dict) -> str | None:
        if not args.text_ctx:
            return None
        if args.ctx_json:
            raw = pred_ctx.get(r["doc"])
            if raw is None:
                return None
            seqp = [tuple(x) for x in raw]
            head = ("Text framings estimated by a text classifier for this article's paragraphs "
                    "(rough, context ONLY — the image may reflect these framings or convey a different one):\n")
            body = text_frame_context(seqp)
            if args.ctx_mode == "counts":
                body = body.split("\n")[0]
            return head + body
        seq = r.get("text_frames_seq")
        if seq is None:  # train / val rows: use the ST1 train annotations of the same doc
            seq = st1_tf.get(r["doc"])
        if seq is None:
            return None
        blk = text_ctx_block(seq)
        if args.ctx_mode == "counts":  # header + frame-counts line only (drop the paragraph sequence)
            blk = "\n".join(blk.split("\n")[:2])
        return blk

    effort_tag = args.effort or "default"
    if args.ctx_json:
        ctx_suffix = "pctx_" + args.ctx_mode
    elif args.text_ctx:
        ctx_suffix = "tc" + ("_counts" if args.ctx_mode == "counts" else "")
    else:
        ctx_suffix = ""
    v_suffix = ("" if args.variant == "v1" else f"_{args.variant}") + ctx_suffix
    ckpt_path = HERE / f"results/llm_st2_zeroshot_{args.tag}{v_suffix}_effort-{effort_tag}_{split_name}.json"
    ckpt_path.parent.mkdir(exist_ok=True)
    done: dict[str, dict] = load_done_ckpt(ckpt_path)
    todo = [r for r in items if r["image"] not in done]
    print(f"[st2-vlm] items={len(items)} done={len(done)} todo={len(todo)} effort={effort_tag} "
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
                print(f"[st2-vlm] {k}/{len(todo)} ({k / (time.time() - t0) * 60:.1f}/min)")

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
