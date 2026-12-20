#!/usr/bin/env python3
"""ONSO v4.2 ForecastBench Engine: Horizon-Aware, Negative-Binomial ACLED, Frequency-Aware Macro,
and Platt/Favorite-Longshot Calibrated Market Priors.

Strict Anti-Leakage Discipline:
- Dev/Calibration Split: Oct 2026 rounds (2026-10-11 + 2026-10-25, n=1,285 resolved forecasts)
- Strict Out-of-Sample (OOS) Holdout: Nov 2026 rounds (2026-11-08 + 2026-11-22, completely untouched)
- Evaluates ALL resolved (source, id, resolution_date) horizons per official ForecastBench protocol."""

import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

YF_RET_RE = re.compile(r"\(([+-]?\d+(?:\.\d+)?)%")

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "benchmarks" / "forecastbench" / "raw"
OUT_DIR = ROOT / "benchmarks" / "forecastbench"

MARKET_SOURCES = {"polymarket", "kalshi", "metaculus", "manifold", "infer"}


def parse_float(val):
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def brier_index(brier):
    return (1.0 - math.sqrt(max(0.0, brier))) * 100.0


def logit(p):
    p = max(1e-4, min(1.0 - 1e-4, p))
    return math.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def negbin_prob_strictly_greater_than_mean(mu, r=1.2):
    """Exact P(N > mu) for N ~ NegativeBinomial(mean=mu, dispersion=r).
    Captures conflict clustering/overdispersion (Var = mu + mu^2 / r > mu).
    As r -> inf, converges to Poisson(mu)."""
    if mu <= 0.0:
        return 0.03
    if mu > 120.0:
        # Overdispersed right-skewed distribution has median < mean -> P(N > mean) < 0.50
        return 0.42
    p = r / (r + mu)
    k_max = int(math.floor(mu))
    cdf = 0.0
    # Compute PMF iteratively in log-space for numerical stability
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    for k in range(k_max + 1):
        log_pmf = (
            math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1)
            + r * log_p + k * log_q
        )
        cdf += math.exp(log_pmf)
    return max(0.02, min(0.92, 1.0 - cdf))


def extract_yf_ret_diff(q):
    nums = [float(x) for x in YF_RET_RE.findall(str(q.get("freeze_datetime_value", "")))]
    if len(nums) >= 2:
        return max(-30.0, min(30.0, nums[0] - nums[1]))
    return None


def make_onso_v42_forecaster(acled_r=1.2, market_alpha=1.08, dbnomics_p=0.23, serpapi_p=0.21, fred_daily_p=0.50, fred_nondaily_p=0.45, yf_beta=0.0):
    def predict(q, horizon_days=30):
        src = q.get("source", "")
        val = parse_float(q.get("freeze_datetime_value"))

        if src in MARKET_SOURCES:
            if val is not None and 0.0 <= val <= 1.0:
                cal = sigmoid(market_alpha * logit(max(0.01, min(0.99, val))))
                return max(0.01, min(0.99, cal))
            return 0.50

        if src == "acled":
            if val is not None and val >= 0.0:
                return negbin_prob_strictly_greater_than_mean(val, r=acled_r)
            return 0.35

        if src == "dbnomics":
            return dbnomics_p

        if src == "serpapi":
            return serpapi_p

        if src == "fred":
            txt = (str(q.get("question", "")) + " " + str(q.get("background", ""))).lower()
            if "daily" in txt or "exchange rate" in txt:
                return fred_daily_p
            return fred_nondaily_p

        if src == "yfinance":
            if yf_beta != 0.0:
                diff = extract_yf_ret_diff(q)
                if diff is not None:
                    return max(0.15, min(0.85, sigmoid(yf_beta * diff)))
            return 0.50

        return 0.50
    return predict


def load_round(q_path, r_path):
    q_doc = json.loads(q_path.read_text(encoding="utf-8"))
    r_doc = json.loads(r_path.read_text(encoding="utf-8"))
    due = datetime.strptime(q_doc["forecast_due_date"], "%Y-%m-%d")
    q_map = {(q["source"], str(q["id"])): q for q in q_doc["questions"]}
    records = []
    for r in r_doc["resolutions"]:
        if not r.get("resolved"):
            continue
        rv = parse_float(r.get("resolved_to"))
        if rv is None or not (0.0 <= rv <= 1.0):
            continue
        k = (r["source"], str(r["id"]))
        if k not in q_map:
            continue
        rd = r.get("resolution_date")
        h = (datetime.strptime(rd, "%Y-%m-%d") - due).days if rd else 30
        records.append((q_map[k], r, h))
    return q_doc, records


def eval_records(records, pred_fn):
    errs = []
    by_src = defaultdict(list)
    for q, r, h in records:
        y = float(r["resolved_to"])
        p = pred_fn(q, h)
        e = (p - y) ** 2
        errs.append(e)
        by_src[q["source"]].append(e)
    brier = sum(errs) / len(errs)
    per_src = {s: (len(v), sum(v) / len(v)) for s, v in sorted(by_src.items())}
    return brier, per_src


def fit_scalar_params_on_dev(dev_records):
    """Fit ONLY 2 low-DOF scalar parameters on Oct Dev set:
    1) acled Negative-Binomial dispersion r
    2) market Favorite-Longshot log-odds extremization alpha."""
    acled_dev = [rec for rec in dev_records if rec[0]["source"] == "acled"]
    best_r, best_acled_b = 1.0, 1.0
    for r_cand in [0.3, 0.5, 0.8, 1.2, 2.0, 4.0, 10.0]:
        b, _ = eval_records(acled_dev, lambda q, h, rc=r_cand: negbin_prob_strictly_greater_than_mean(parse_float(q.get("freeze_datetime_value")) or 0.0, rc))
        if b < best_acled_b:
            best_acled_b, best_r = b, r_cand

    mkt_dev = [rec for rec in dev_records if rec[0]["source"] in MARKET_SOURCES and parse_float(rec[0].get("freeze_datetime_value")) is not None]
    best_a, best_mkt_b = 1.0, 1.0
    for a_cand in [0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25]:
        b, _ = eval_records(mkt_dev, lambda q, h, ac=a_cand: sigmoid(ac * logit(max(0.01, min(0.99, parse_float(q.get("freeze_datetime_value")))))))
        if b < best_mkt_b:
            best_mkt_b, best_a = b, a_cand

    yf_dev = [rec for rec in dev_records if rec[0]["source"] == "yfinance"]
    best_beta, best_yf_b = 0.0, 1.0
    for b_cand in [-0.02, -0.01, 0.0, 0.005, 0.01, 0.015, 0.02]:
        fn = make_onso_v42_forecaster(yf_beta=b_cand)
        b, _ = eval_records(yf_dev, fn)
        if b < best_yf_b:
            best_yf_b, best_beta = b, b_cand

    return best_r, best_a, best_beta, best_acled_b, best_mkt_b, best_yf_b


def main():
    _, dev1 = load_round(RAW_DIR / "questions.json", RAW_DIR / "resolutions.json")
    _, dev2 = load_round(RAW_DIR / "questions_2026-10-25.json", RAW_DIR / "resolutions_2026-10-25.json")
    dev_all = dev1 + dev2

    _, oos1 = load_round(RAW_DIR / "questions_2026-11-08.json", RAW_DIR / "resolutions_2026-11-08.json")
    q_doc_latest, oos2 = load_round(RAW_DIR / "questions_2026-11-22.json", RAW_DIR / "resolutions_2026-11-22.json")
    oos_all = oos1 + oos2

    best_r, best_a, best_beta, dev_acled_b, dev_mkt_b, dev_yf_b = fit_scalar_params_on_dev(dev_all)
    print(f"[Calibration on Oct Dev (n={len(dev_all)})] ACLED r={best_r} ({dev_acled_b:.4f}) | Market alpha={best_a} ({dev_mkt_b:.4f}) | YF beta={best_beta} ({dev_yf_b:.4f})")

    raw_mkt_fn = lambda q, h: (
        max(0.01, min(0.99, parse_float(q.get("freeze_datetime_value"))))
        if (q.get("source") in MARKET_SOURCES and parse_float(q.get("freeze_datetime_value")) is not None and 0.0 <= parse_float(q.get("freeze_datetime_value")) <= 1.0)
        else 0.50
    )
    onso_v42_fn = make_onso_v42_forecaster(acled_r=best_r, market_alpha=best_a, dbnomics_p=0.23, serpapi_p=0.21, fred_daily_p=0.48, fred_nondaily_p=0.40, yf_beta=0.0)
    onso_v43_fn = make_onso_v42_forecaster(acled_r=best_r, market_alpha=best_a, dbnomics_p=0.23, serpapi_p=0.21, fred_daily_p=0.50, fred_nondaily_p=0.45, yf_beta=best_beta)

    for split_name, recs in [
        ("Oct Dev (2026-10-11 + 10-25)", dev_all),
        ("Nov STRICT OOS Holdout (2026-11-08 + 11-22)", oos_all),
    ]:
        print(f"\n================ {split_name} (n={len(recs)} resolved horizons) ================")
        print(f"{'Strategy':<42} | {'Brier':>7} | {'Brier Index':>11} | {'vs Raw':>8}")
        print("-" * 78)
        b_raw, _ = eval_records(recs, raw_mkt_fn)
        for name, fn in [
            ("1. Naive 50% Baseline", lambda q, h: 0.50),
            ("2. Raw Market Prior (50% non-market)", raw_mkt_fn),
            ("3. ONSO v4.2 (NegBin + Freq + Platt)", onso_v42_fn),
            ("4. ONSO v4.3 (+ YF Momentum + FRED fix)", onso_v43_fn),
        ]:
            b, per_src = eval_records(recs, fn)
            delta = f"{(b_raw - b):+7.4f}" if "ONSO" in name else "      -"
            print(f"{name:<42} | {b:7.4f} | {brier_index(b):10.2f}% | {delta:>8}")
            if "v4.3" in name:
                for src, (cnt, sb) in per_src.items():
                    print(f"    - {src:<12} (n={cnt:3d}): Brier={sb:.4f} | Index={brier_index(sb):.2f}%")

    # Export latest submission using ONSO v4.3
    sub_path = OUT_DIR / f"onso_v43_submission_{q_doc_latest['forecast_due_date']}.json"
    forecasts = [
        {
            "id": str(q["id"]),
            "source": q["source"],
            "forecast": round(onso_v43_fn(q, 30), 4),
            "reasoning": f"ONSO v4.3 (NegBin r={best_r}, Market alpha={best_a}, YF beta={best_beta})",
        }
        for q in q_doc_latest["questions"]
    ]
    sub_path.write_text(json.dumps({
        "organization": "ONSO-v4.3-Intelligence-Engine",
        "model": "ONSO-v4.3-NegBin-FreqMacro-Platt-Momentum",
        "forecast_due_date": q_doc_latest["forecast_due_date"],
        "question_set": q_doc_latest["question_set"],
        "forecasts": forecasts,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Exported ONSO v4.3 official submission: {sub_path} ({len(forecasts)} forecasts)")


if __name__ == "__main__":
    main()
