#!/usr/bin/env python3
"""ONSO v4.4 Production ForecastBench Submission Generator & Official Schema Validator.

Supports:
  - Auto-downloading any official ForecastBench round `<YYYY-MM-DD>-llm.json` from GitHub.
  - Mode `stat`: Fast (<1s) calibrated ONSO v4.4 statistical engine (NegBin ACLED r=10.0,
    Platt market calibration, frequency-aware FRED/DBnomics/SerpAPI, yfinance reversal).
  - Mode `hybrid`: ONSO v4.4 Stat Prior + DeepSeek-Flash Balanced Steelmanning ACH +
    Symmetric Turing-Good Deciban LLR (with market-efficiency damping).
  - Strict Official ForecastBench Schema Validation (100% coverage, multi-horizon expansion,
    zero NaN/null, [0.01, 0.99] probability bounds, official GCP filename convention).
"""

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(ROOT / "benchmarks" / "metaculus"))

from llm_ach_updater import fuse_prior_with_ach_evidence
from metaculus_client import load_dotenv
from run_ablation_study import call_llm_json
from run_ablation_v44 import V44_STEELMAN_PROMPT
from run_forecastbench_eval import (
    MARKET_SOURCES,
    RAW_DIR,
    make_onso_v42_forecaster,
    parse_float,
)

GITHUB_QS_BASE = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets/question_sets"
SUBMISSIONS_DIR = ROOT / "benchmarks" / "forecastbench" / "submissions"


def ensure_question_set(round_date):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    local_path = RAW_DIR / f"questions_{round_date}.json"
    if not local_path.is_file() or local_path.stat().st_size < 1000:
        url = f"{GITHUB_QS_BASE}/{round_date}-llm.json"
        print(f"[DOWNLOAD] Fetching {url} ...", flush=True)
        subprocess.check_call(["curl", "-sSL", "--retry", "4", url, "-o", str(local_path)])
    return json.loads(local_path.read_text(encoding="utf-8"))


def submission_filename(due_date, organization, set_number=1, anonymous_number=None):
    """Official ForecastBench file name (wiki §4.1 / §6.1).

    Non-anonymous: <due_date>.<organization>.<N>.json   (N in 1..3; only 1 may be non-anonymous)
    Anonymous:     <due_date>.anonymous-<anon>.<N>.json (organization fields become "Anonymous <anon>")
    """
    if anonymous_number is not None:
        return f"{due_date}.anonymous-{int(anonymous_number)}.{int(set_number)}.json"
    return f"{due_date}.{organization}.{int(set_number)}.json"


def validate_submission(q_doc, sub_doc):
    """Strict official ForecastBench submission validator. Raises AssertionError on any defect."""
    required_top = ["organization", "model", "model_organization", "question_set", "forecasts"]
    for k in required_top:
        assert k in sub_doc and sub_doc[k], f"Missing top-level field: {k}"

    expected_keys = set()
    for q in q_doc["questions"]:
        rds = q.get("resolution_dates")
        if isinstance(rds, list) and len(rds) > 0:
            for rd in rds:
                expected_keys.add((q["source"], str(q["id"]), str(rd)))
        else:
            expected_keys.add((q["source"], str(q["id"]), None))

    seen_keys = set()
    for f in sub_doc["forecasts"]:
        k = (f["source"], str(f["id"]), f.get("resolution_date"))
        assert k not in seen_keys, f"Duplicate forecast key: {k}"
        seen_keys.add(k)
        p = f["forecast"]
        assert isinstance(p, (int, float)) and math.isfinite(p), f"Invalid probability for {k}: {p}"
        assert 0.01 <= p <= 0.99, f"Probability out of [0.01, 0.99] for {k}: {p}"

    missing = expected_keys - seen_keys
    extra = seen_keys - expected_keys
    assert not missing, f"Missing {len(missing)} required forecasts (sample: {list(missing)[:3]})"
    assert not extra, f"Unexpected {len(extra)} extra forecasts (sample: {list(extra)[:3]})"
    return len(seen_keys)


def generate_submission(round_date, mode="stat", organization="ONSO-Research", model_name="ONSO-v4.4", hybrid_limit=None,
                        set_number=1, anonymous_number=None):
    load_dotenv()
    q_doc = ensure_question_set(round_date)
    due_date = q_doc["forecast_due_date"]
    due_dt = datetime.strptime(due_date, "%Y-%m-%d")
    questions = q_doc["questions"]

    if anonymous_number is not None:
        org_field = f"Anonymous {int(anonymous_number)}"
    else:
        org_field = organization

    stat_fn = make_onso_v42_forecaster(
        acled_r=10.0,
        market_alpha=1.12,
        dbnomics_p=0.23,
        serpapi_p=0.21,
        fred_daily_p=0.50,
        fred_nondaily_p=0.45,
        yf_beta=-0.02,
    )

    api_key = os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    llm_model = os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"

    if mode == "hybrid" and not api_key:
        raise ValueError("Hybrid mode requires ONSO_LLM_API_KEY in .env")

    forecasts = []
    llm_used = 0
    src_counts = Counter()

    for idx, q in enumerate(questions, 1):
        src = q["source"]
        qid = str(q["id"])
        is_mkt = src in MARKET_SOURCES
        val = parse_float(q.get("freeze_datetime_value"))
        rds = q.get("resolution_dates")
        horizons = rds if (isinstance(rds, list) and len(rds) > 0) else [None]

        # Base statistical prior for this question
        p_raw = max(0.01, min(0.99, val)) if (is_mkt and val is not None and 0.0 <= val <= 1.0) else None
        p_base = p_raw if (mode == "hybrid" and is_mkt and p_raw is not None) else stat_fn(q, 30)

        # Optional LLM Balanced Steelmanning ACH update (once per question)
        delta_db = 0.0
        used_llm_here = False
        if mode == "hybrid" and (hybrid_limit is None or llm_used < hybrid_limit):
            max_shift = 0.35 if is_mkt else 0.85
            ctx = (
                f"Source: {src} ({'Liquid Prediction Market' if is_mkt else 'Statistical/Data Series'})\n"
                f"Freeze-date value ({due_date}): {str(q.get('freeze_datetime_value', ''))[:200]}\n"
                f"Calibrated Prior: {p_base:.3f}\n"
                f"Question: {str(q.get('question', ''))[:500]}\n"
                f"Background: {str(q.get('background', ''))[:800]}"
            )
            try:
                ach = call_llm_json(
                    V44_STEELMAN_PROMPT.format(due_date=due_date),
                    ctx,
                    llm_model,
                    base_url,
                    api_key,
                    reasoning_effort=os.getenv("ONSO_LLM_REASONING_EFFORT") or None,
                )
                ev = ach.get("evidence", []) if isinstance(ach.get("evidence"), list) else []
                fused = fuse_prior_with_ach_evidence(p_base, ev, max_shift_logit=max_shift, mode="forecast")
                p_final = fused["posterior_p"]
                delta_db = fused["delta_db"]
                llm_used += 1
                used_llm_here = True
            except Exception as exc:
                print(f"  [WARN] Q {src}:{qid} LLM fallback to stat: {exc}", flush=True)
                p_final = p_base
        else:
            p_final = p_base

        for rd in horizons:
            h_days = (datetime.strptime(rd, "%Y-%m-%d") - due_dt).days if rd else 30
            # Mild horizon-aware calibration for multi-horizon series
            p_h = p_final if used_llm_here else stat_fn(q, h_days)
            p_h = round(max(0.01, min(0.99, float(p_h))), 4)
            forecasts.append(
                {
                    "id": qid,
                    "source": src,
                    "resolution_date": rd,
                    "forecast": p_h,
                    "reasoning": (
                        f"ONSO v4.4 Hybrid ({llm_model}, prior={p_base:.3f}, delta={delta_db:+.1f}dB)"
                        if used_llm_here
                        else f"ONSO v4.4 Calibrated Stat (NegBin r=10, Platt alpha=1.12, h={h_days}d)"
                    ),
                }
            )
            src_counts[src] += 1

    # Official schema: exactly the 5 keys from the wiki §4.2 data dictionary.
    sub_doc = {
        "organization": org_field,
        "model": f"{model_name}-{'Hybrid' if mode == 'hybrid' else 'Stat'}",
        "model_organization": org_field,
        "question_set": f"{round_date}-llm.json",
        "forecasts": forecasts,
    }

    total_validated = validate_submission(q_doc, sub_doc)

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = SUBMISSIONS_DIR / submission_filename(due_date, org_field, set_number, anonymous_number)
    out_file.write_text(json.dumps(sub_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[VALIDATED OK] Official ForecastBench Submission Ready!")
    print(f"  Round            : {round_date} (due {due_date})")
    print(f"  Mode             : {mode} (LLM calls={llm_used})")
    print(f"  Total Forecasts  : {total_validated} across {len(questions)} questions")
    print(f"  Source Breakdown : {dict(sorted(src_counts.items()))}")
    print(f"  Output File      : {out_file}")
    print(f"  File Size        : {out_file.stat().st_size / 1024:.1f} KB")
    return out_file


def main():
    ap = argparse.ArgumentParser(description="ONSO v4.4 Official ForecastBench Submission Generator")
    ap.add_argument("--round", required=True, help="ForecastBench round date YYYY-MM-DD (e.g. 2026-12-06 or 2026-12-20)")
    ap.add_argument("--mode", choices=["stat", "hybrid"], default="stat", help="stat (1s) or hybrid (stat + DeepSeek-Flash ACH)")
    ap.add_argument("--org", default="ONSO-Research", help="Organization name for ForecastBench leaderboard")
    ap.add_argument("--model", default="ONSO-v4.4", help="Model name for ForecastBench leaderboard")
    ap.add_argument("--hybrid-limit", type=int, default=None, help="Optional cap on LLM calls in hybrid mode")
    ap.add_argument("--set-number", type=int, default=1, help="Forecast set number N in <due>.<org>.<N>.json (1..3)")
    ap.add_argument("--anonymous-number", type=int, default=None, help="FRI-assigned anonymous number: file <due>.anonymous-<N>.<i>.json, org fields 'Anonymous <N>'")
    args = ap.parse_args()
    generate_submission(args.round, mode=args.mode, organization=args.org, model_name=args.model, hybrid_limit=args.hybrid_limit,
                        set_number=args.set_number, anonymous_number=args.anonymous_number)


if __name__ == "__main__":
    main()
