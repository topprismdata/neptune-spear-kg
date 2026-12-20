#!/usr/bin/env python3
"""ONSO v4.3 Automated Metaculus Forecasting Bot.

Pipeline per open binary question:
  1. Fetch full question + resolution criteria from Metaculus API.
  2. Gather live OSINT news headlines via Google News RSS (zero extra API key).
  3. Prompt OpenAI-compatible LLM (MiniMax CN / DeepSeek-Flash) under the ONSO v4.3
     NATO Admiralty (A1-F6) + Popperian ACH protocol to produce:
       - Calibrated outside-view base_rate_prior
       - 2-6 independent supporting / falsifying evidence items
  4. Deterministically compute posterior probability via Turing-Good Deciban LLR
     (imported from benchmarks/forecastbench/llm_ach_updater.py).
  5. In --dry-run (default), print & save dossier without posting;
     In --submit, post probability_yes to Metaculus + append to predictions_log.jsonl.
"""

import argparse
import datetime
import json
import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_ach_updater import fuse_prior_with_ach_evidence
from metaculus_client import MetaculusClient, load_dotenv

DEFAULT_TOURNAMENTS = [
    "fall-futureeval-2026",
    "minibench",
    "metaculus-cup-fall-2026",
]

ONSO_BOT_SYSTEM_PROMPT = """You are an intelligence analyst operating under the ONSO v4.3 NATO Admiralty (A1-F6) + Popperian ACH protocol.
Today's date is {today}.

Given a forecasting question, its exact resolution criteria, and live OSINT news snippets:
1. Establish a calibrated outside-view `base_rate_prior` in [0.02, 0.98] considering the remaining days until resolution.
   - Pay special attention to short horizons (e.g., if only days remain before deadline and an event requires major unannounced institutional/physical steps, base_rate_prior should be very low; if an event is already effectively locked in, base_rate_prior should be high).
2. Extract 2 to 6 independent factual evidence items (supporting or contradicting "Yes").
   - Assign each item an Admiralty code: Reliability A-F (A=official/verified, B=major wire/credible, C=secondary, D=unconfirmed) + Credibility 1-6 (1=confirmed, 2=probable, 3=possible, 4=doubtful).
   - Assign `diagnosticity` in [0.1, 1.0]: how strongly this evidence distinguishes Yes from No.
   - Prioritize Popperian falsification (strong contradicting evidence).
3. Return ONLY valid JSON with this exact schema (no markdown commentary outside JSON):
{{
  "base_rate_prior": 0.25,
  "prior_rationale": "concise outside-view reasoning including time horizon",
  "evidence": [
    {{
      "direction": "supports" | "contradicts",
      "admiralty": "B2",
      "diagnosticity": 0.75,
      "summary": "concise factual reason"
    }}
  ]
}}"""


def fetch_osint_news(query, max_items=6):
    """Fetch recent live headlines from Google News RSS (no API key required)."""
    clean_q = re.sub(r"[^\w\s\-']", " ", query).strip()
    words = clean_q.split()[:10]
    q_str = " ".join(words)
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(q_str)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (ONSO-OSINT/4.3)"},
            timeout=12,
        )
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.content)
        items = []
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                items.append(f"[{pub[:16]}] {title}")
        return items
    except Exception:
        return []


def extract_json_object(raw_text):
    """Robustly parse JSON from reasoning models (strips <think> blocks & code fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1).strip()
    return json.loads(cleaned)


def query_onso_llm(question_title, resolution_criteria, close_time, news_snippets, model=None, base_url=None, api_key=None):
    """Calls OpenAI-compatible endpoint (e.g., MiniMax CN DeepSeek-Flash) for structured ACH evidence."""
    load_dotenv()
    api_key = api_key or os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing ONSO_LLM_API_KEY / OPENAI_API_KEY")
    base_url = (base_url or os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    model = model or os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"

    today = datetime.date.today().isoformat()
    news_block = "\n".join(f"- {n}" for n in news_snippets) if news_snippets else "(No live headlines retrieved)"
    user_msg = (
        f"Question: {question_title}\n"
        f"Scheduled Close Time: {close_time}\n"
        f"Resolution Criteria:\n{(resolution_criteria or '')[:1800]}\n\n"
        f"Live OSINT Headlines:\n{news_block}"
    )

    resp = None
    last_err = None
    for attempt in range(2):
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0.15,
                    "max_tokens": 4096,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": ONSO_BOT_SYSTEM_PROMPT.format(today=today)},
                        {
                            "role": "user",
                            "content": user_msg + "\nKeep each evidence summary under 25 words and avoid internal double quotes.",
                        },
                    ],
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            parsed = extract_json_object(content)
            break
        except Exception as exc:
            last_err = exc
            if attempt == 1:
                raise RuntimeError(f"LLM JSON extraction failed after 2 attempts: {last_err}")

    prior = max(0.02, min(0.98, float(parsed.get("base_rate_prior", 0.50))))
    evidence = parsed.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []
    return {
        "model": model,
        "base_rate_prior": prior,
        "prior_rationale": str(parsed.get("prior_rationale", "")).strip(),
        "evidence": evidence,
    }


def forecast_post(post_detail, llm_fn=query_onso_llm, news_fn=fetch_osint_news):
    """Pure orchestration for a single binary post -> structured ONSO v4.3 forecast."""
    q = post_detail["question"]
    title = post_detail.get("title") or q.get("title") or ""
    criteria = "\n".join(
        part
        for part in [
            q.get("resolution_criteria") or "",
            q.get("fine_print") or "",
            (q.get("description") or "")[:600],
        ]
        if part
    )
    close_time = q.get("scheduled_close_time") or ""
    news = news_fn(title) if news_fn else []
    llm_out = llm_fn(title, criteria, close_time, news)

    fused = fuse_prior_with_ach_evidence(
        llm_out["base_rate_prior"],
        llm_out["evidence"],
        max_shift_logit=1.6,
        mode="forecast",
    )
    return {
        "post_id": post_detail["id"],
        "question_id": q["id"],
        "title": title,
        "close_time": close_time,
        "model": llm_out["model"],
        "news_count": len(news),
        "prior_p": fused["prior_p"],
        "posterior_p": fused["posterior_p"],
        "delta_db": fused["delta_db"],
        "prior_rationale": llm_out["prior_rationale"],
        "evidence": llm_out["evidence"],
    }


def format_admiralty_comment(result):
    lines = [
        f"**ONSO v4.3 Admiralty + Popperian ACH Forecast** (`{result['model']}`)",
        f"- **Prior**: `{result['prior_p']:.2%}` | **Turing-Good Shift**: `{result['delta_db']:+.2f} dB` | **Posterior**: **`{result['posterior_p']:.2%}`**",
        f"- **Outside View**: {result['prior_rationale']}",
        "",
        "**Admiralty Evidence Matrix**:",
    ]
    for ev in result["evidence"]:
        icon = "+" if ev.get("direction") == "supports" else "-"
        lines.append(
            f"- [{ev.get('admiralty', 'C3')} | diag={ev.get('diagnosticity', 0.5)}] ({icon}) {ev.get('summary', '')}"
        )
    return "\n".join(lines)


def run_bot(tournaments, submit=False, force=False, limit=None, comment=False):
    client = MetaculusClient()
    me = client.whoami()
    print(f"[ONSO Bot v4.3] Authenticated as {me.get('username')} (id={me.get('id')}, is_bot={me.get('is_bot')})")
    print(f"[ONSO Bot v4.3] Mode: {'LIVE SUBMIT' if submit else 'DRY-RUN'} | Tournaments: {', '.join(tournaments)}")

    results = []
    seen_qids = set()
    log_path = Path(__file__).resolve().parent / "predictions_log.jsonl"
    report_path = Path(__file__).resolve().parent / "latest_run_report.json"

    for slug in tournaments:
        try:
            posts = client.list_open_posts(slug, question_types=("binary",))
        except Exception as exc:
            print(f"[WARN] Tournament {slug}: {exc}")
            continue
        print(f"\n=== Tournament: {slug} | Open Binary Questions: {len(posts)} ===")
        for p in posts:
            q = p["question"]
            qid = q["id"]
            if qid in seen_qids:
                continue
            seen_qids.add(qid)

            if limit is not None and len(results) >= limit:
                break

            try:
                detail = client.get_post(p["id"])
                already = bool(((detail.get("question") or {}).get("my_forecasts") or {}).get("latest"))
                if already and not force:
                    print(f"  [SKIP] Post {p['id']} (Q={qid}) already forecasted.", flush=True)
                    continue
                res = forecast_post(detail)
            except Exception as q_exc:
                print(f"  [ERROR] Post {p['id']} (Q={qid}): {q_exc}", flush=True)
                continue
            res["tournament"] = slug
            res["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            res["submitted"] = False

            print(
                f"  [FORECAST] Post {res['post_id']} (Q={res['question_id']}) | "
                f"Prior={res['prior_p']:.2%} -> Post={res['posterior_p']:.2%} ({res['delta_db']:+.2f} dB) | "
                f"News={res['news_count']} | {res['title'][:65]}",
                flush=True,
            )

            if submit:
                client.submit_binary_forecast(res["question_id"], res["posterior_p"])
                res["submitted"] = True
                if comment:
                    try:
                        client.post_comment(res["post_id"], format_admiralty_comment(res), is_private=True)
                    except Exception as c_exc:
                        print(f"    [WARN] Comment skipped: {c_exc}")
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(f"    -> SUBMITTED {res['posterior_p']:.4f} to Q={res['question_id']}")

            results.append(res)

    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Processed {len(results)} question(s). Report saved to {report_path}")
    return results


def submit_from_report(report_path, comment=False):
    client = MetaculusClient()
    me = client.whoami()
    print(f"[ONSO Bot v4.3] Authenticated as {me.get('username')} (id={me.get('id')}, is_bot={me.get('is_bot')})", flush=True)
    items = json.loads(Path(report_path).read_text(encoding="utf-8"))
    log_path = Path(__file__).resolve().parent / "predictions_log.jsonl"
    submitted_count = 0
    for res in items:
        qid = res["question_id"]
        pid = res["post_id"]
        p = res["posterior_p"]
        client.submit_binary_forecast(qid, p)
        res["submitted"] = True
        res["submitted_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        comment_ok = False
        if comment:
            try:
                client.post_comment(pid, format_admiralty_comment(res), is_private=True)
                comment_ok = True
            except Exception as c_exc:
                print(f"  [WARN] Post {pid} comment skipped: {c_exc}", flush=True)
        res["comment_posted"] = comment_ok
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
        submitted_count += 1
        print(
            f"  [SUBMITTED] Post {pid} (Q={qid}) -> {p:.4f} | comment={comment_ok} | {res['title'][:60]}",
            flush=True,
        )
    Path(report_path).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Submitted {submitted_count}/{len(items)} forecasts.", flush=True)
    return items


def main():
    parser = argparse.ArgumentParser(description="ONSO v4.3 Metaculus Automated Forecasting Bot")
    parser.add_argument(
        "--tournaments",
        default=",".join(DEFAULT_TOURNAMENTS),
        help="Comma-separated Metaculus tournament slugs",
    )
    parser.add_argument("--submit", action="store_true", help="Actually submit forecasts to Metaculus (default is dry-run)")
    parser.add_argument("--from-report", default=None, help="Submit exact reviewed forecasts from a dry-run JSON report")
    parser.add_argument("--force", action="store_true", help="Re-forecast questions already answered by this bot")
    parser.add_argument("--comment", action="store_true", help="Also post private Admiralty rationale comment on submit")
    parser.add_argument("--limit", type=int, default=None, help="Max questions to process in one run")
    args = parser.parse_args()

    if args.from_report:
        if not args.submit:
            raise SystemExit("Use --from-report together with --submit")
        submit_from_report(args.from_report, comment=args.comment)
        return

    slugs = [s.strip() for s in args.tournaments.split(",") if s.strip()]
    run_bot(slugs, submit=args.submit, force=args.force, limit=args.limit, comment=args.comment)


if __name__ == "__main__":
    main()
