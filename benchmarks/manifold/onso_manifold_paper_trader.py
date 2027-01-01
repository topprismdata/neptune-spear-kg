#!/usr/bin/env python3
"""ONSO v4.3 Manifold Markets Live Paper-Trading & Kelly Edge Detector.

Connects to Manifold Markets' public REST API (zero API key required for paper trading;
optional MANIFOLD_API_KEY enables live trading) to:
  1. Discover high-liquidity real-world binary markets closing within 7 days.
  2. Use the live Manifold market probability (Platt-calibrated) as prior_p.
  3. Pull live Google News OSINT + MiniMax CN DeepSeek-Flash NATO Admiralty / Popperian ACH.
  4. Compute Turing-Good Deciban posterior_p and 0.25x Fractional Kelly position sizing.
  5. Log paper trades to benchmarks/manifold/paper_trades.jsonl and auto-score resolved ROI via --score.
"""

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(ROOT / "benchmarks" / "metaculus"))

from llm_ach_updater import fuse_prior_with_ach_evidence
from metaculus_client import load_dotenv
from onso_metaculus_bot import extract_json_object, fetch_osint_news

MANIFOLD_API = "https://api.manifold.markets/v0"
TRADES_PATH = Path(__file__).resolve().parent / "paper_trades.jsonl"

MANIFOLD_SYSTEM_PROMPT = """You are an intelligence analyst operating under the ONSO v4.3 NATO Admiralty (A1-F6) + Popperian ACH protocol.
Today is {today}.
You are evaluating a live prediction market with current market price p_market = {p_mkt:.2%}.
DO NOT blindly agree with the market, and DO NOT move away from the market without concrete factual evidence.
Extract 2 to 5 independent evidence items from the live OSINT headlines and structural base rates:
- Admiralty: A1..F6 (use C3/D4 if uncertain; A1/B2 only for verified facts).
- diagnosticity: 0.1..1.0 (use <=0.30 if the fact is already fully priced into the market!).
Return ONLY strict JSON:
{{
  "evidence": [
    {{
      "direction": "supports" | "contradicts",
      "admiralty": "B2",
      "diagnosticity": 0.45,
      "summary": "under 20 words without double quotes"
    }}
  ]
}}"""


def fractional_kelly(p_true, p_mkt, frac=0.25, max_bet_frac=0.10):
    """Computes direction ('YES'/'NO'/'PASS') and fraction of bankroll to wager."""
    edge = p_true - p_mkt
    if abs(edge) < 0.04:
        return "PASS", 0.0, edge
    if edge > 0:
        # Buying YES at price p_mkt -> net odds b = (1 - p_mkt) / p_mkt
        f_full = (p_true - p_mkt) / max(1e-4, 1.0 - p_mkt)
        return "YES", round(min(max_bet_frac, max(0.0, frac * f_full)), 4), edge
    else:
        # Buying NO at price (1 - p_mkt)
        q_true = 1.0 - p_true
        q_mkt = 1.0 - p_mkt
        f_full = (q_true - q_mkt) / max(1e-4, 1.0 - q_mkt)
        return "NO", round(min(max_bet_frac, max(0.0, frac * f_full)), 4), edge


def fetch_closing_markets(limit=5):
    resp = requests.get(
        f"{MANIFOLD_API}/search-markets",
        params={
            "filter": "closing-week",
            "contractType": "BINARY",
            "sort": "liquidity",
            "limit": 30,
        },
        timeout=20,
    )
    resp.raise_for_status()
    markets = resp.json()
    now_ms = int(time.time() * 1000)
    picked = []
    for m in markets:
        if m.get("isResolved") or m.get("outcomeType") != "BINARY":
            continue
        p = m.get("probability")
        close_ms = m.get("closeTime") or 0
        if p is None or not (0.04 <= float(p) <= 0.96):
            continue
        if close_ms <= now_ms + 3600 * 1000:
            continue
        q = (m.get("question") or "").strip()
        # Skip pure self-referential Manifold meta/game markets
        if any(tok in q.lower() for tok in ("manifold", "mana", "this market", "my ", "will i ", "coinflip", "lottery")):
            continue
        picked.append(m)
        if len(picked) >= limit:
            break
    return picked


def query_manifold_ach(question, p_mkt, close_iso, news, model, base_url, api_key):
    today = datetime.date.today().isoformat()
    news_block = "\n".join(f"- {n}" for n in news) if news else "(No live headlines retrieved)"
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": 0.1,
            "max_tokens": 3072,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": MANIFOLD_SYSTEM_PROMPT.format(today=today, p_mkt=p_mkt)},
                {
                    "role": "user",
                    "content": f"Market Question: {question}\nCloses: {close_iso}\nLive Market Price: {p_mkt:.2%}\n\nLive OSINT Headlines:\n{news_block}",
                },
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    parsed = extract_json_object(resp.json()["choices"][0]["message"].get("content") or "")
    ev = parsed.get("evidence", [])
    return ev if isinstance(ev, list) else []


def run_paper_trades(limit=5, bankroll=1000.0):
    load_dotenv()
    api_key = os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    model = os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"

    markets = fetch_closing_markets(limit=limit)
    print(f"[ONSO Manifold Paper Trader] Found {len(markets)} high-liquidity real-world binary markets closing this week", flush=True)
    trades = []
    for m in markets:
        mid = m["id"]
        q = m["question"]
        p_mkt = float(m["probability"])
        close_iso = datetime.datetime.fromtimestamp(m["closeTime"] / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        news = fetch_osint_news(q, max_items=5)
        try:
            ev = query_manifold_ach(q, p_mkt, close_iso, news, model, base_url, api_key)
        except Exception as exc:
            print(f"  [WARN] {mid} skipped: {exc}", flush=True)
            continue
        fused = fuse_prior_with_ach_evidence(p_mkt, ev, max_shift_logit=0.85, mode="forecast")
        p_onso = fused["posterior_p"]
        side, f_kelly, edge = fractional_kelly(p_onso, p_mkt)
        stake = round(bankroll * f_kelly, 2)
        rec = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "market_id": mid,
            "url": m.get("url"),
            "question": q,
            "close_time_utc": close_iso,
            "p_market": round(p_mkt, 4),
            "p_onso": round(p_onso, 4),
            "delta_db": fused["delta_db"],
            "edge": round(edge, 4),
            "action": side,
            "kelly_frac": f_kelly,
            "paper_stake": stake,
            "news_count": len(news),
            "evidence": ev,
        }
        trades.append(rec)
        with TRADES_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"  [{side:4s} M${stake:6.2f}] Mkt={p_mkt:.2%} -> ONSO={p_onso:.2%} (edge={edge:+.2%}, {fused['delta_db']:+.1f}dB) | {q[:60]}",
            flush=True,
        )
    print(f"\n[SAVED] {len(trades)} paper trades logged to {TRADES_PATH}", flush=True)


def _get_market(market_id, attempts=3, timeout=15):
    """Fetch one market with retries — the Manifold API intermittently drops
    connections (RemoteDisconnected); a retry keeps the daily settle from failing."""
    last = None
    for i in range(attempts):
        try:
            return requests.get(f"{MANIFOLD_API}/market/{market_id}", timeout=timeout).json()
        except Exception as e:  # noqa: BLE001
            last = e
            if i + 1 < attempts:
                time.sleep(2 + 3 * i)
    raise last


def score_paper_trades():
    if not TRADES_PATH.is_file():
        print("No paper trades logged yet.")
        return
    lines = [json.loads(l) for l in TRADES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    resolved, pending = 0, 0
    pnl, staked, b_mkt, b_onso = 0.0, 0.0, 0.0, 0.0
    for t in lines:
        r = _get_market(t['market_id'])
        res = r.get("resolution")
        if res not in ("YES", "NO"):
            pending += 1
            continue
        y = 1.0 if res == "YES" else 0.0
        resolved += 1
        b_mkt += (t["p_market"] - y) ** 2
        b_onso += (t["p_onso"] - y) ** 2
        if t["action"] == "YES":
            staked += t["paper_stake"]
            pnl += t["paper_stake"] * ((1.0 - t["p_market"]) / t["p_market"]) if y == 1.0 else -t["paper_stake"]
        elif t["action"] == "NO":
            staked += t["paper_stake"]
            pnl += t["paper_stake"] * (t["p_market"] / (1.0 - t["p_market"])) if y == 0.0 else -t["paper_stake"]
    print(f"[Manifold Paper Score] Resolved={resolved}, Pending={pending}")
    if resolved:
        print(f"  Brier: Market={b_mkt/resolved:.4f} vs ONSO={b_onso/resolved:.4f} | Paper PnL=M${pnl:+.2f} on M${staked:.2f} staked")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        score_paper_trades()
    else:
        run_paper_trades(limit=args.limit)
