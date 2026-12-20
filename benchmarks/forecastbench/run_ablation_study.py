#!/usr/bin/env python3
"""Controlled 4-Arm A/B Ablation Study for ONSO v4.3 on ForecastBench Strict OOS Holdout.

Isolates the exact causal contribution of the ONSO v4.3 framework (calibrated statistical prior
+ NATO Admiralty A1-F6 ratings + Popperian Asymmetric ACH + bounded Turing-Good Deciban LLR)
against:
  - Arm 0: Raw Market / Naive 0.50 baseline
  - Arm 1: ONSO v4.3 Statistical Prior Only (zero LLM)
  - Arm 2: Bare DeepSeek-Flash Direct Probability (zero ONSO structure)
  - Arm 3: Full ONSO v4.3 Hybrid (Stat Prior + DeepSeek-Flash Admiralty/ACH + Turing-Good LLR)

Strict Anti-Leakage:
  - Uses ForecastBench 2026-11-08 strict OOS holdout split.
  - Zero web search; both Arm 2 and Arm 3 receive identical freeze-date question context.
"""

import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(ROOT / "benchmarks" / "metaculus"))

from llm_ach_updater import fuse_prior_with_ach_evidence
from metaculus_client import load_dotenv
from run_forecastbench_eval import (
    MARKET_SOURCES,
    RAW_DIR,
    brier_index,
    load_round,
    make_onso_v42_forecaster,
    parse_float,
)

BARE_SYSTEM_PROMPT = """You are a forecasting model. Given a forecasting question, its background, and its freeze-date value as of {due_date}, estimate the probability that it resolves Yes.
Return ONLY strict JSON:
{{"probability": 0.50, "reason": "short one-sentence reason"}}"""

ONSO_ACH_SYSTEM_PROMPT = """You are an intelligence analyst operating under the ONSO v4.3 NATO Admiralty (A1-F6) + Popperian ACH protocol as of {due_date}.
Given a forecasting question, its background, its freeze-date value, and a calibrated statistical prior, DO NOT guess a final probability directly.
Instead, extract 2 to 4 independent evidence items (supporting or contradicting Yes) based ONLY on the question structure, base rates, and freeze-date context:
- Admiralty code: A-F (source reliability) + 1-6 (info credibility). Use C3/D4 if uncertain; reserve A1/B2 for hard structural facts.
- diagnosticity: 0.1 to 1.0 (use <=0.35 if evidence is weak or already priced into the market prior!).
- Prioritize Popperian falsification (contradicting evidence).
Return ONLY strict JSON:
{{
  "evidence": [
    {{
      "direction": "supports" | "contradicts",
      "admiralty": "B2",
      "diagnosticity": 0.4,
      "summary": "under 20 words without double quotes"
    }}
  ]
}}"""


def extract_json(raw_text):
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1).strip()
    return json.loads(cleaned)


def call_llm_json(system_prompt, user_prompt, model, base_url, api_key, reasoning_effort=None):
    """reasoning_effort: MiniMax third-party DeepSeek-Flash (V4.1-Flash-1214) thinking control.
    None -> omit (platform default: thinking ON, effort=high). 'none' disables thinking
    (temp/top_p free, ~2-4x cheaper+ faster — right default for structured ACH extraction)."""
    for attempt in range(2):
        try:
            payload = {
                "model": model,
                "temperature": 0.1,
                "max_tokens": 3072,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            return extract_json(content)
        except Exception as exc:
            if attempt == 1:
                raise RuntimeError(f"LLM failed after 2 attempts: {exc}")
            time.sleep(1.5)


def sample_stratified(records, n_market=12, n_nonmarket=12, seed=42):
    rng = random.Random(seed)
    # Deduplicate by (source, id), keeping earliest resolved horizon
    by_key = {}
    for q, r, h in records:
        k = (q["source"], str(q["id"]))
        if k not in by_key or h < by_key[k][2]:
            by_key[k] = (q, r, h)

    market_pool = [rec for rec in by_key.values() if rec[0]["source"] in MARKET_SOURCES]
    nonmarket_pool = [rec for rec in by_key.values() if rec[0]["source"] not in MARKET_SOURCES]

    # Stratify across individual sources round-robin
    def pick_balanced(pool, target_n):
        buckets = defaultdict(list)
        for rec in pool:
            buckets[rec[0]["source"]].append(rec)
        for b in buckets.values():
            b.sort(key=lambda x: str(x[0]["id"]))
            rng.shuffle(b)
        picked = []
        srcs = sorted(buckets.keys())
        while len(picked) < target_n and any(buckets[s] for s in srcs):
            for s in srcs:
                if buckets[s] and len(picked) < target_n:
                    picked.append(buckets[s].pop())
        return picked

    return pick_balanced(market_pool, n_market) + pick_balanced(nonmarket_pool, n_nonmarket)


def log_loss(p, y):
    p = max(1e-3, min(1.0 - 1e-3, float(p)))
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def compute_ece(pairs, n_bins=5):
    bins = [[] for _ in range(n_bins)]
    for p, y in pairs:
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, y))
    total = len(pairs)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_p = sum(p for p, _ in b) / len(b)
        avg_y = sum(y for _, y in b) / len(b)
        ece += (len(b) / total) * abs(avg_p - avg_y)
    return ece


def paired_bootstrap_diff(errs_a, errs_b, n_boot=2000, seed=42):
    """Computes mean(A - B) and 95% CI. Positive means B is better (lower error)."""
    rng = random.Random(seed)
    n = len(errs_a)
    diffs = [a - b for a, b in zip(errs_a, errs_b)]
    obs = sum(diffs) / n
    samples = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    p_b_better = sum(1 for s in samples if s > 0) / n_boot
    return obs, lo, hi, p_b_better


def run_ablation(n_market=12, n_nonmarket=12):
    load_dotenv()
    api_key = os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    model = os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"
    if not api_key:
        raise ValueError("Missing ONSO_LLM_API_KEY in .env")

    q_doc, records = load_round(
        RAW_DIR / "questions_2026-11-08.json",
        RAW_DIR / "resolutions_2026-11-08.json",
    )
    due_date = q_doc["forecast_due_date"]
    sample = sample_stratified(records, n_market=n_market, n_nonmarket=n_nonmarket, seed=42)
    stat_fn = make_onso_v42_forecaster(
        acled_r=10.0, market_alpha=1.2, dbnomics_p=0.23, serpapi_p=0.21,
        fred_daily_p=0.50, fred_nondaily_p=0.45, yf_beta=-0.02,
    )

    print(f"[ONSO v4.3 Ablation] Model={model} | Split=2026-11-08 OOS Holdout | n={len(sample)}", flush=True)
    rows = []
    for idx, (q, r, h) in enumerate(sample, 1):
        src = q["source"]
        y = float(r["resolved_to"])
        val = parse_float(q.get("freeze_datetime_value"))
        p_raw = max(0.01, min(0.99, val)) if (src in MARKET_SOURCES and val is not None and 0.0 <= val <= 1.0) else 0.50
        p_stat = stat_fn(q, h)

        q_text = str(q.get("question", ""))[:500]
        bg_text = str(q.get("background", ""))[:800]
        freeze_str = str(q.get("freeze_datetime_value", ""))[:200]
        ctx = (
            f"Source: {src}\n"
            f"Resolution Horizon: {h} days\n"
            f"Freeze-date value ({due_date}): {freeze_str}\n"
            f"Question: {q_text}\n"
            f"Background: {bg_text}"
        )

        # Arm 2: Bare LLM Direct Probability
        bare_out = call_llm_json(
            BARE_SYSTEM_PROMPT.format(due_date=due_date),
            ctx,
            model, base_url, api_key,
        )
        p_bare = max(0.01, min(0.99, float(bare_out.get("probability", 0.50))))

        # Arm 3: ONSO v4.3 Full Hybrid (Stat Prior + Admiralty/ACH + Turing-Good LLR)
        ach_out = call_llm_json(
            ONSO_ACH_SYSTEM_PROMPT.format(due_date=due_date),
            ctx + f"\nCalibrated Statistical Prior: {p_stat:.3f}",
            model, base_url, api_key,
        )
        evidence = ach_out.get("evidence", []) if isinstance(ach_out.get("evidence"), list) else []
        fused = fuse_prior_with_ach_evidence(p_stat, evidence, max_shift_logit=1.2)
        p_onso = fused["posterior_p"]

        row = {
            "idx": idx,
            "source": src,
            "is_market": src in MARKET_SOURCES,
            "id": str(q["id"]),
            "horizon_days": h,
            "question": q_text[:120],
            "y": y,
            "p_raw": round(p_raw, 4),
            "p_stat": round(p_stat, 4),
            "p_bare_llm": round(p_bare, 4),
            "p_onso_hybrid": round(p_onso, 4),
            "delta_db": fused["delta_db"],
            "evidence_count": len(evidence),
            "brier_raw": round((p_raw - y) ** 2, 5),
            "brier_stat": round((p_stat - y) ** 2, 5),
            "brier_bare": round((p_bare - y) ** 2, 5),
            "brier_onso": round((p_onso - y) ** 2, 5),
            "ll_raw": round(log_loss(p_raw, y), 5),
            "ll_stat": round(log_loss(p_stat, y), 5),
            "ll_bare": round(log_loss(p_bare, y), 5),
            "ll_onso": round(log_loss(p_onso, y), 5),
        }
        rows.append(row)
        print(
            f"  [{idx:02d}/{len(sample)}] {src:10s} y={int(y)} | Raw={p_raw:.2f} Stat={p_stat:.2f} "
            f"Bare={p_bare:.2f} ONSO={p_onso:.2f} ({fused['delta_db']:+.1f}dB) | "
            f"Brier(Bare={row['brier_bare']:.3f} vs ONSO={row['brier_onso']:.3f})",
            flush=True,
        )

    def summarize(subset, label):
        arms = [
            ("Arm 0: Raw Market / Naive", "p_raw", "brier_raw", "ll_raw"),
            ("Arm 1: ONSO v4.3 Stat-Only", "p_stat", "brier_stat", "ll_stat"),
            ("Arm 2: Bare DeepSeek-Flash", "p_bare_llm", "brier_bare", "ll_bare"),
            ("Arm 3: ONSO v4.3 Full Hybrid", "p_onso_hybrid", "brier_onso", "ll_onso"),
        ]
        out = {}
        print(f"\n=== {label} (n={len(subset)}) ===")
        for name, pk, bk, lk in arms:
            b = sum(r[bk] for r in subset) / len(subset)
            ll = sum(r[lk] for r in subset) / len(subset)
            ece = compute_ece([(r[pk], r["y"]) for r in subset], n_bins=5)
            idx_score = brier_index(b)
            out[name] = {"brier": round(b, 4), "index": round(idx_score, 2), "log_loss": round(ll, 4), "ece": round(ece, 4)}
            print(f"  {name:30s} | Brier={b:.4f} (Idx={idx_score:.2f}%) | LogLoss={ll:.4f} | ECE={ece:.4f}")
        return out

    summary_all = summarize(rows, "OVERALL OOS HOLDOUT")
    summary_mkt = summarize([r for r in rows if r["is_market"]], "MARKET SUBSET")
    summary_non = summarize([r for r in rows if not r["is_market"]], "NON-MARKET SUBSET")

    b_obs, b_lo, b_hi, b_prob = paired_bootstrap_diff([r["brier_bare"] for r in rows], [r["brier_onso"] for r in rows])
    l_obs, l_lo, l_hi, l_prob = paired_bootstrap_diff([r["ll_bare"] for r in rows], [r["ll_onso"] for r in rows])
    print("\n=== PAIRED BOOTSTRAP (Arm 2 Bare LLM minus Arm 3 ONSO Hybrid; positive = ONSO wins) ===")
    print(f"  Brier Gain  : {b_obs:+.4f} (95% CI [{b_lo:+.4f}, {b_hi:+.4f}]) | P(ONSO better)={b_prob:.1%}")
    print(f"  LogLoss Gain: {l_obs:+.4f} (95% CI [{l_lo:+.4f}, {l_hi:+.4f}]) | P(ONSO better)={l_prob:.1%}")

    artifact = {
        "model": model,
        "split": "2026-11-08_oos_holdout",
        "n": len(rows),
        "summary_overall": summary_all,
        "summary_market": summary_mkt,
        "summary_nonmarket": summary_non,
        "bootstrap_bare_vs_onso": {
            "brier_gain": round(b_obs, 4),
            "brier_ci95": [round(b_lo, 4), round(b_hi, 4)],
            "brier_p_onso_better": round(b_prob, 4),
            "logloss_gain": round(l_obs, 4),
            "logloss_ci95": [round(l_lo, 4), round(l_hi, 4)],
            "logloss_p_onso_better": round(l_prob, 4),
        },
        "rows": rows,
    }
    out_path = ROOT / "benchmarks" / "forecastbench" / "ablation_results_v43.json"
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    run_ablation(n_market=12, n_nonmarket=12)
