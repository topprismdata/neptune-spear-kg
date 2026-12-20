#!/usr/bin/env python3
"""ONSO v4.4 Real-World Multi-Source Fact-Checking Benchmark on Official AVeriTeC Dev Set.

Evaluates 4-class real-world claim verification:
  - Supported
  - Refuted
  - Conflicting Evidence/Cherrypicking  (maps directly to ONSO Yager DST Conflict K!)
  - Not Enough Evidence                 (maps directly to ONSO Yager DST Ignorance Theta!)

Controlled A/B Comparison on 24 stratified real AVeriTeC claims (6 per class, seed=42):
  - Arm A: Bare DeepSeek-Flash direct 4-class classification
  - Arm B: ONSO v4.4 NATO Admiralty (A1-F6) + Yager DST Conflict/Ignorance Decomposition
"""

import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "forecastbench"))
sys.path.insert(0, str(ROOT / "benchmarks" / "metaculus"))

from metaculus_client import load_dotenv
from run_ablation_study import call_llm_json

LABELS = [
    "Supported",
    "Refuted",
    "Conflicting Evidence/Cherrypicking",
    "Not Enough Evidence",
]

REL_W = {"A": 1.0, "B": 0.85, "C": 0.70, "D": 0.45, "E": 0.20, "F": 0.35}
CRED_W = {"1": 1.0, "2": 0.85, "3": 0.65, "4": 0.35, "5": 0.15, "6": 0.25}

BARE_FACTCHECK_PROMPT = """You are a fact-checking classifier. Given a real-world claim and retrieved Q&A web evidence, classify the claim into EXACTLY ONE of these 4 labels:
- "Supported"
- "Refuted"
- "Conflicting Evidence/Cherrypicking"
- "Not Enough Evidence"

Return ONLY strict JSON:
{"label": "<one of the 4 exact strings>", "reason": "one short sentence"}"""

ONSO_FACTCHECK_PROMPT = """You are an intelligence analyst operating under the ONSO v4.4 NATO Admiralty (A1-F6) + Yager Dempster-Shafer protocol.
Given a real-world claim and retrieved Q&A web evidence items, DO NOT pick a final label directly.
Instead, evaluate EACH independent piece of evidence (2 to 6 items) and return strict JSON:
- direction: "supports" (supports the claim), "contradicts" (refutes the claim), or "insufficient" (does not answer/verify the claim)
- admiralty: A1-F6 (A/B=official gov, statistical bureau, major wire/fact-checker; C=general media; D/E/F=satire/blog/unverified)
- strength: 0.1 to 1.0 (how directly this evidence establishes or refutes the claim; use <=0.25 if tangential or missing key proof)
- cherrypicking_flag: true if the claim cites a real number/quote accurately BUT omits crucial context that changes the meaning; else false.

Return ONLY strict JSON:
{
  "cherrypicking_flag": false,
  "evidence": [
    {"direction": "supports" | "contradicts" | "insufficient", "admiralty": "B2", "strength": 0.8, "summary": "under 18 words without double quotes"}
  ]
}"""


def format_qa_evidence(questions_arr):
    lines = []
    if questions_arr is None:
        return "(No evidence retrieved)"
    for i, q_obj in enumerate(list(questions_arr)[:6], 1):
        q_txt = q_obj.get("question", "")
        ans_list = q_obj.get("answers")
        ans_parts = []
        if ans_list is not None:
            for a in list(ans_list)[:2]:
                a_txt = a.get("answer") or ""
                b_exp = a.get("boolean_explanation") or ""
                src = a.get("source_url") or a.get("cached_source_url") or ""
                part = a_txt + (f" ({b_exp})" if b_exp else "")
                if src:
                    part += f" [src: {src[:75]}]"
                ans_parts.append(part)
        lines.append(f"Q{i}: {q_txt}\n   A: {' ; '.join(ans_parts)}")
    return "\n".join(lines)[:2800]


def yager_classify_4way(evidence_items, cherrypicking_flag=False):
    """Deterministic ONSO v4.4 Yager DST 4-class decision rule.
    Separates Belief(Support), Belief(Refute), Conflict K, and Ignorance Theta."""
    m_s, m_r, m_u = 0.0, 0.0, 1.0
    conflict_k = 0.0
    sup_mass_raw, ref_mass_raw = 0.0, 0.0

    for ev in evidence_items:
        d = str(ev.get("direction", "insufficient")).lower()
        code = str(ev.get("admiralty", "C3")).upper()
        w = REL_W.get(code[:1], 0.35) * CRED_W.get(code[1:2], 0.25)
        st = max(0.05, min(1.0, float(ev.get("strength", 0.5))))
        eff = min(0.95, w * st)

        if d == "supports":
            b_s, b_r, b_u = eff, 0.0, 1.0 - eff
            sup_mass_raw += eff
        elif d == "contradicts":
            b_s, b_r, b_u = 0.0, eff, 1.0 - eff
            ref_mass_raw += eff
        else:
            b_s, b_r, b_u = 0.0, 0.0, 1.0

        k = m_s * b_r + m_r * b_s
        conflict_k += k
        ns = m_s * b_s + m_s * b_u + m_u * b_s
        nr = m_r * b_r + m_r * b_u + m_u * b_r
        nu = m_u * b_u + k  # Yager absorbs conflict into ignorance/ambiguity!
        m_s, m_r, m_u = ns, nr, nu

    # 4-class epistemological decision boundary:
    # 1. Explicit conflict K or cherrypicking with dual-sided evidence -> Conflicting Evidence
    if (conflict_k >= 0.16 and sup_mass_raw >= 0.25 and ref_mass_raw >= 0.25) or (
        cherrypicking_flag and sup_mass_raw >= 0.20 and ref_mass_raw >= 0.20
    ):
        pred = "Conflicting Evidence/Cherrypicking"
    # 2. High ignorance Theta (very little directional belief mass) -> Not Enough Evidence
    elif max(m_s, m_r) < 0.28 and (sup_mass_raw + ref_mass_raw) < 0.45:
        pred = "Not Enough Evidence"
    # 3. Clear directional dominance
    elif m_s > m_r:
        pred = "Supported"
    else:
        pred = "Refuted"

    return {
        "label": pred,
        "m_support": round(m_s, 3),
        "m_refute": round(m_r, 3),
        "conflict_k": round(conflict_k, 3),
        "ignorance_theta": round(m_u, 3),
    }


def macro_f1(y_true, y_pred):
    f1s = {}
    for lbl in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[lbl] = round((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0, 4)
    return round(sum(f1s.values()) / len(LABELS), 4), f1s


def main():
    load_dotenv()
    api_key = os.getenv("ONSO_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ONSO_LLM_BASE_URL") or "https://api.minimaxi.com/v1").rstrip("/")
    model = os.getenv("ONSO_FORECAST_MODEL") or "DeepSeek-Flash"

    df = pd.read_parquet(ROOT / "benchmarks" / "averitec" / "dev.parquet")
    rng = random.Random(42)
    sample_rows = []
    for lbl in LABELS:
        sub = df[df["label"] == lbl].reset_index(drop=True)
        idxs = list(range(len(sub)))
        rng.shuffle(idxs)
        for i in idxs[:6]:
            sample_rows.append(sub.iloc[i])

    print(f"[ONSO v4.4 AVeriTeC 4-Class Fact-Checking] Model={model} | n={len(sample_rows)} (6 per class)", flush=True)
    y_true, y_bare, y_onso = [], [], []
    records = []

    for idx, r in enumerate(sample_rows, 1):
        claim = str(r["claim"])
        true_lbl = str(r["label"])
        ev_text = format_qa_evidence(r["questions"])
        ctx = f"Claim ({r.get('claim_date', '')}, Speaker: {r.get('speaker', '')}):\n{claim}\n\nRetrieved Evidence:\n{ev_text}"

        bare = call_llm_json(BARE_FACTCHECK_PROMPT, ctx, model, base_url, api_key)
        pred_bare = bare.get("label", "Not Enough Evidence")
        if pred_bare not in LABELS:
            pred_bare = "Not Enough Evidence"

        onso_raw = call_llm_json(ONSO_FACTCHECK_PROMPT, ctx, model, base_url, api_key)
        ev_items = onso_raw.get("evidence", []) if isinstance(onso_raw.get("evidence"), list) else []
        yager = yager_classify_4way(ev_items, cherrypicking_flag=bool(onso_raw.get("cherrypicking_flag", False)))
        pred_onso = yager["label"]

        y_true.append(true_lbl)
        y_bare.append(pred_bare)
        y_onso.append(pred_onso)

        records.append({
            "idx": idx,
            "claim": claim[:120],
            "true": true_lbl,
            "bare": pred_bare,
            "onso": pred_onso,
            "yager": yager,
        })
        print(
            f"  [{idx:02d}/24] True={true_lbl[:11]:11s} | Bare={pred_bare[:11]:11s} ({'OK' if pred_bare==true_lbl else 'XX'}) | "
            f"ONSO={pred_onso[:11]:11s} ({'OK' if pred_onso==true_lbl else 'XX'}) | K={yager['conflict_k']:.2f} Th={yager['ignorance_theta']:.2f}",
            flush=True,
        )

    acc_bare = sum(1 for t, p in zip(y_true, y_bare) if t == p) / len(y_true)
    acc_onso = sum(1 for t, p in zip(y_true, y_onso) if t == p) / len(y_true)
    mf1_bare, per_bare = macro_f1(y_true, y_bare)
    mf1_onso, per_onso = macro_f1(y_true, y_onso)

    print("\n=== AVeriTeC 4-Class Official Dev Benchmark Summary (n=24, balanced 6/class) ===")
    print(f"  Arm A (Bare DeepSeek-Flash)    | Acc={acc_bare:.1%} | Macro-F1={mf1_bare:.4f} | Per-Class={per_bare}")
    print(f"  Arm B (ONSO v4.4 Yager DST)    | Acc={acc_onso:.1%} | Macro-F1={mf1_onso:.4f} | Per-Class={per_onso}")

    out_path = ROOT / "benchmarks" / "averitec" / "averitec_results_v44.json"
    out_path.write_text(
        json.dumps(
            {
                "model": model,
                "n": len(y_true),
                "bare": {"accuracy": round(acc_bare, 4), "macro_f1": mf1_bare, "per_class_f1": per_bare},
                "onso_v44": {"accuracy": round(acc_onso, 4), "macro_f1": mf1_onso, "per_class_f1": per_onso},
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
