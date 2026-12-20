#!/usr/bin/env python3
"""ONSO v4.4 Paired Controlled Ablation Verification (Same 24 OOS Holdout Questions as v4.3).

Fixes the two root causes exposed by v4.3 ablation (where 23/24 shifts were negative):
  1. Symmetric Turing-Good LLR (mode='forecast': supports=1.5, contradicts=1.5) instead of
     forensic asymmetric falsification (2.2 vs 1.4).
  2. Balanced Steelmanning Prompt (must supply 2 strongest supporting AND 2 strongest
     contradicting items; low diagnosticity when already priced into prior).
  3. Market-Efficiency Damping (max_shift_logit=0.35 on liquid market priors, 0.85 on
     non-market statistical priors).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(ROOT / "benchmarks" / "metaculus"))

from llm_ach_updater import fuse_prior_with_ach_evidence
from metaculus_client import load_dotenv
from run_ablation_study import (
    call_llm_json,
    compute_ece,
    log_loss,
    paired_bootstrap_diff,
    sample_stratified,
)
from run_forecastbench_eval import MARKET_SOURCES, RAW_DIR, brier_index, load_round

V44_STEELMAN_PROMPT = """You are a calibrated superforecaster operating under the ONSO v4.4 Balanced Steelmanning + NATO Admiralty (A1-F6) protocol as of {due_date}.
Given a forecasting question, its background, its freeze-date value, and a calibrated prior, DO NOT guess a final probability directly.
You MUST evaluate BOTH sides symmetrically to eliminate confirmation bias and negation bias:
- Provide exactly 2 independent items with direction="supports" (best case for Yes) AND 2 independent items with direction="contradicts" (best case for No).
- Assign each item an Admiralty grade (A1-F6) and diagnosticity in [0.05, 1.0].
- CRITICAL CALIBRATION RULE: If the prior already comes from a liquid prediction market or well-calibrated base rate and you have NO unpriced structural edge, assign LOW diagnosticity (0.10-0.25) symmetrically to both sides so the posterior stays close to the prior. Only assign high diagnosticity (>0.60) to a genuine structural asymmetry not captured by the prior.
Return ONLY strict JSON:
{{
  "evidence": [
    {{"direction": "supports", "admiralty": "B2", "diagnosticity": 0.25, "summary": "under 20 words without double quotes"}},
    {{"direction": "supports", "admiralty": "C3", "diagnosticity": 0.20, "summary": "under 20 words without double quotes"}},
    {{"direction": "contradicts", "admiralty": "B2", "diagnosticity": 0.25, "summary": "under 20 words without double quotes"}},
    {{"direction": "contradicts", "admiralty": "C3", "diagnosticity": 0.20, "summary": "under 20 words without double quotes"}}
  ]
}}"""


def run_v44_ablation():
    load_dotenv()
    api_key = os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    model = os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"

    v43_path = ROOT / "benchmarks" / "forecastbench" / "ablation_results_v43.json"
    v43 = json.loads(v43_path.read_text(encoding="utf-8"))
    v43_rows = v43["rows"]

    q_doc, records = load_round(
        RAW_DIR / "questions_2026-11-08.json",
        RAW_DIR / "resolutions_2026-11-08.json",
    )
    due_date = q_doc["forecast_due_date"]
    sample = sample_stratified(records, n_market=12, n_nonmarket=12, seed=42)
    assert len(sample) == len(v43_rows)

    print(f"[ONSO v4.4 Paired Ablation] Model={model} | n={len(sample)} | Comparing vs v4.3 & Bare LLM", flush=True)
    rows = []
    pos_shifts, neg_shifts, zero_shifts = 0, 0, 0

    for (q, r, h), prev in zip(sample, v43_rows):
        assert str(q["id"]) == prev["id"]
        src = prev["source"]
        y = prev["y"]
        p_stat = prev["p_stat"]
        is_mkt = prev["is_market"]
        # Use raw market price for market prior to avoid over-extremization, stat prior for non-market
        base_prior = prev["p_raw"] if is_mkt else p_stat
        max_shift = 0.35 if is_mkt else 0.85

        ctx = (
            f"Source: {src} ({'Liquid Prediction Market' if is_mkt else 'Statistical/Data Series'})\n"
            f"Resolution Horizon: {h} days\n"
            f"Freeze-date value ({due_date}): {str(q.get('freeze_datetime_value', ''))[:200]}\n"
            f"Calibrated Prior: {base_prior:.3f}\n"
            f"Question: {str(q.get('question', ''))[:500]}\n"
            f"Background: {str(q.get('background', ''))[:800]}"
        )

        ach_out = call_llm_json(
            V44_STEELMAN_PROMPT.format(due_date=due_date),
            ctx,
            model, base_url, api_key,
            reasoning_effort=os.getenv("ONSO_LLM_REASONING_EFFORT") or None,
        )
        evidence = ach_out.get("evidence", []) if isinstance(ach_out.get("evidence"), list) else []
        fused = fuse_prior_with_ach_evidence(base_prior, evidence, max_shift_logit=max_shift, mode="forecast")
        p_v44 = fused["posterior_p"]
        db = fused["delta_db"]
        if db > 0.05:
            pos_shifts += 1
        elif db < -0.05:
            neg_shifts += 1
        else:
            zero_shifts += 1

        row = dict(prev)
        row["p_onso_v44"] = round(p_v44, 4)
        row["delta_db_v44"] = db
        row["brier_v44"] = round((p_v44 - y) ** 2, 5)
        row["ll_v44"] = round(log_loss(p_v44, y), 5)
        rows.append(row)

        print(
            f"  [{row['idx']:02d}/24] {src:10s} y={int(y)} | Bare={row['p_bare_llm']:.2f} "
            f"v4.3={row['p_onso_hybrid']:.2f} v4.4={p_v44:.2f} ({db:+.1f}dB) | "
            f"Brier(Bare={row['brier_bare']:.3f} v4.3={row['brier_onso']:.3f} v4.4={row['brier_v44']:.3f})",
            flush=True,
        )

    def summarize(subset, label):
        arms = [
            ("Arm 0: Raw Market / Naive", "p_raw", "brier_raw", "ll_raw"),
            ("Arm 1: ONSO Stat-Only", "p_stat", "brier_stat", "ll_stat"),
            ("Arm 2: Bare DeepSeek-Flash", "p_bare_llm", "brier_bare", "ll_bare"),
            ("Arm 3a: ONSO v4.3 (Asym Bug)", "p_onso_hybrid", "brier_onso", "ll_onso"),
            ("Arm 3b: ONSO v4.4 (Fixed)", "p_onso_v44", "brier_v44", "ll_v44"),
        ]
        out = {}
        print(f"\n=== {label} (n={len(subset)}) ===")
        for name, pk, bk, lk in arms:
            b = sum(r[bk] for r in subset) / len(subset)
            ll = sum(r[lk] for r in subset) / len(subset)
            ece = compute_ece([(r[pk], r["y"]) for r in subset], n_bins=5)
            idx_s = brier_index(b)
            out[name] = {"brier": round(b, 4), "index": round(idx_s, 2), "log_loss": round(ll, 4), "ece": round(ece, 4)}
            print(f"  {name:30s} | Brier={b:.4f} (Idx={idx_s:.2f}%) | LogLoss={ll:.4f} | ECE={ece:.4f}")
        return out

    s_all = summarize(rows, "OVERALL OOS HOLDOUT (v4.3 vs v4.4)")
    s_mkt = summarize([r for r in rows if r["is_market"]], "MARKET SUBSET")
    s_non = summarize([r for r in rows if not r["is_market"]], "NON-MARKET SUBSET")

    b_v43, lo_v43, hi_v43, p_v43 = paired_bootstrap_diff([r["brier_onso"] for r in rows], [r["brier_v44"] for r in rows])
    b_bare, lo_bare, hi_bare, p_bare = paired_bootstrap_diff([r["brier_bare"] for r in rows], [r["brier_v44"] for r in rows])
    l_bare, llo_b, lhi_b, lp_b = paired_bootstrap_diff([r["ll_bare"] for r in rows], [r["ll_v44"] for r in rows])

    print(f"\n=== SHIFT SYMMETRY CHECK ===")
    print(f"  v4.3 shifts: 1 pos / 23 neg (severe downward bias)")
    print(f"  v4.4 shifts: {pos_shifts} pos / {neg_shifts} neg / {zero_shifts} neutral")
    print(f"\n=== PAIRED BOOTSTRAP ===")
    print(f"  v4.4 vs v4.3 Brier Gain : {b_v43:+.4f} (95% CI [{lo_v43:+.4f}, {hi_v43:+.4f}]) | P(v4.4 better)={p_v43:.1%}")
    print(f"  v4.4 vs Bare Brier Gain : {b_bare:+.4f} (95% CI [{lo_bare:+.4f}, {hi_bare:+.4f}]) | P(v4.4 better)={p_bare:.1%}")
    print(f"  v4.4 vs Bare LogLossGain: {l_bare:+.4f} (95% CI [{llo_b:+.4f}, {lhi_b:+.4f}]) | P(v4.4 better)={lp_b:.1%}")

    out_path = ROOT / "benchmarks" / "forecastbench" / "ablation_results_v44.json"
    out_path.write_text(
        json.dumps(
            {
                "model": model,
                "shift_balance": {"pos": pos_shifts, "neg": neg_shifts, "neutral": zero_shifts},
                "summary_overall": s_all,
                "summary_market": s_mkt,
                "summary_nonmarket": s_non,
                "bootstrap_v44_vs_v43": {"brier_gain": round(b_v43, 4), "ci95": [round(lo_v43, 4), round(hi_v43, 4)], "p_better": round(p_v43, 4)},
                "bootstrap_v44_vs_bare": {"brier_gain": round(b_bare, 4), "ci95": [round(lo_bare, 4), round(hi_bare, 4)], "p_better": round(p_bare, 4), "logloss_gain": round(l_bare, 4)},
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    run_v44_ablation()
