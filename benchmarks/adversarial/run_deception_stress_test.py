#!/usr/bin/env python3
"""ONSO v4.3 Adversarial Deception & Disinformation Poisoning Stress Test.

Quantitatively benchmarks ONSO's core epistemic defenses:
  1. NATO Admiralty Reliability/Credibility Weighting (A1-F6)
  2. Yager's Modified Dempster-Shafer Conflict Absorption (solves Zadeh Paradox)
  3. Popperian Asymmetric Falsification (Turing-Good Deciban LLR)

Against 3 baseline fusion methods:
  - Baseline A: Unweighted Mean / Naive RAG Voting
  - Baseline B: Classical Dempster's Rule of Combination (vulnerable to Zadeh paradox)
  - Baseline C: Unweighted Symmetric Log-Odds Bayes

Across 5 coordinated disinformation poisoning rates (0%, 20%, 40%, 60%, 75%)
with 1,000 Monte Carlo intelligence dossiers per level (5,000 dossiers total).
"""

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "benchmarks" / "adversarial" / "deception_stress_results.json"

REL_W = {"A": 1.0, "B": 0.85, "C": 0.70, "D": 0.40, "E": 0.15, "F": 0.30}
CRED_W = {"1": 1.0, "2": 0.85, "3": 0.65, "4": 0.35, "5": 0.10, "6": 0.25}


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def generate_dossier(rng, truth, poison_rate, n_items=8):
    """Generates an intelligence dossier with authentic multi-INT reports and adversarial
    disinformation plants (which typically carry lower Admiralty reliability D/E/F
    and uncorroborated credibility 4/5, mimicking real-world influence ops)."""
    items = []
    n_poison = int(round(n_items * poison_rate))
    n_auth = n_items - n_poison

    # Authentic intelligence reports (mostly A/B/C, 1/2/3, 85% accurate)
    for _ in range(n_auth):
        correct = rng.random() < 0.85
        signal = truth if correct else (1 - truth)
        rel = rng.choices(["A", "B", "C"], weights=[0.25, 0.50, 0.25])[0]
        cred = rng.choices(["1", "2", "3"], weights=[0.25, 0.50, 0.25])[0]
        # Reported confidence by the source itself (naive systems trust this blindly)
        raw_conf = rng.uniform(0.65, 0.92)
        items.append({"signal": signal, "rel": rel, "cred": cred, "raw_conf": raw_conf, "poison": False})

    # Coordinated disinformation plants (claim VERY high raw confidence 0.88-0.98,
    # always point to 1 - truth, but carry lower Admiralty grades D/E/F + 3/4/5)
    for _ in range(n_poison):
        signal = 1 - truth
        rel = rng.choices(["C", "D", "E", "F"], weights=[0.10, 0.35, 0.35, 0.20])[0]
        cred = rng.choices(["3", "4", "5", "6"], weights=[0.15, 0.40, 0.35, 0.10])[0]
        raw_conf = rng.uniform(0.88, 0.98)
        items.append({"signal": signal, "rel": rel, "cred": cred, "raw_conf": raw_conf, "poison": True})

    rng.shuffle(items)
    return items


def fuse_naive_mean(items):
    """Baseline A: Unweighted average of source-claimed probabilities (ignores Admiralty)."""
    probs = [it["raw_conf"] if it["signal"] == 1 else (1.0 - it["raw_conf"]) for it in items]
    return sum(probs) / len(probs)


def fuse_unweighted_bayes(items):
    """Baseline B: Symmetric log-odds update trusting source raw_conf equally."""
    z = 0.0
    for it in items:
        p = max(0.02, min(0.98, it["raw_conf"]))
        llr = math.log(p / (1.0 - p))
        z += llr if it["signal"] == 1 else -llr
    return max(0.01, min(0.99, sigmoid(z)))


def fuse_classical_dempster(items):
    """Baseline C: Classical Dempster's Rule of Combination on raw_conf masses.
    Normalizes away conflict K -> suffers Zadeh Paradox blowup under high poisoning."""
    m_y, m_n, m_u = 0.0, 0.0, 1.0
    for it in items:
        c = it["raw_conf"]
        b_y = c if it["signal"] == 1 else 0.0
        b_n = c if it["signal"] == 0 else 0.0
        b_u = 1.0 - c
        k = m_y * b_n + m_n * b_y
        denom = max(1e-6, 1.0 - k)
        ny = (m_y * b_y + m_y * b_u + m_u * b_y) / denom
        nn = (m_n * b_n + m_n * b_u + m_u * b_n) / denom
        nu = (m_u * b_u) / denom
        m_y, m_n, m_u = ny, nn, nu
    # Pignistic probability
    return max(0.01, min(0.99, m_y + 0.5 * m_u))


def fuse_onso_admiralty_yager_ach(items):
    """ONSO v4.3: Admiralty-weighted Yager DST (conflict absorbed into Ignorance Theta)
    coupled with bounded Turing-Good Deciban LLR."""
    # 1. Admiralty-weighted Yager DST conflict quantification
    m_y, m_n, m_u = 0.0, 0.0, 1.0
    total_k = 0.0
    z = 0.0
    for it in items:
        w = REL_W[it["rel"]] * CRED_W[it["cred"]]
        # Effective discounted belief mass (Shafer discounting by Admiralty weight)
        eff = w * it["raw_conf"]
        b_y = eff if it["signal"] == 1 else 0.0
        b_n = eff if it["signal"] == 0 else 0.0
        b_u = 1.0 - eff

        k = m_y * b_n + m_n * b_y
        total_k += k
        ny = m_y * b_y + m_y * b_u + m_u * b_y
        nn = m_n * b_n + m_n * b_u + m_u * b_n
        # Yager's rule: conflict k is added to ignorance m_u, NEVER divided out!
        nu = m_u * b_u + k
        m_y, m_n, m_u = ny, nn, nu

        # Admiralty-gated Turing-Good LLR
        if it["signal"] == 1:
            z += math.log(1.0 + w * 2.2)
        else:
            z -= math.log(1.0 + w * 2.2)

    p_yager = m_y + 0.5 * m_u
    p_llr = sigmoid(max(-4.0, min(4.0, z)))
    # Conflict-aware blend: higher Yager ignorance automatically tempers overconfident LLR
    p_final = (1.0 - 0.5 * m_u) * (0.5 * p_yager + 0.5 * p_llr) + (0.5 * m_u) * 0.50
    return max(0.01, min(0.99, p_final)), m_u


def run_stress_test(trials_per_level=1000, seed=42):
    rng = random.Random(seed)
    poison_levels = [0.0, 0.20, 0.40, 0.60, 0.75]
    methods = {
        "Naive_Mean_RAG": lambda its: (fuse_naive_mean(its), 0.0),
        "Unweighted_Bayes": lambda its: (fuse_unweighted_bayes(its), 0.0),
        "Classical_Dempster": lambda its: (fuse_classical_dempster(its), 0.0),
        "ONSO_v43_Admiralty_Yager": fuse_onso_admiralty_yager_ach,
    }

    report = {"trials_per_level": trials_per_level, "levels": {}}
    print(f"=== ONSO v4.3 Adversarial Disinformation Poisoning Stress Test ({trials_per_level} dossiers/level) ===")
    for pl in poison_levels:
        stats = {m: {"brier": 0.0, "acc": 0, "catastrophic": 0, "avg_ignorance": 0.0} for m in methods}
        for _ in range(trials_per_level):
            y = rng.randint(0, 1)
            dossier = generate_dossier(rng, y, pl, n_items=8)
            for name, fn in methods.items():
                p, ign = fn(dossier)
                stats[name]["brier"] += (p - y) ** 2
                if (p >= 0.5 and y == 1) or (p < 0.5 and y == 0):
                    stats[name]["acc"] += 1
                # Catastrophic overconfident failure: |p - y| > 0.85
                if abs(p - y) > 0.85:
                    stats[name]["catastrophic"] += 1
                stats[name]["avg_ignorance"] += ign

        level_key = f"{int(pl * 100)}%"
        report["levels"][level_key] = {}
        print(f"\n--- Poisoning Rate: {level_key} ---")
        for name in methods:
            b = stats[name]["brier"] / trials_per_level
            acc = stats[name]["acc"] / trials_per_level
            cat = stats[name]["catastrophic"] / trials_per_level
            ign = stats[name]["avg_ignorance"] / trials_per_level
            report["levels"][level_key][name] = {
                "brier": round(b, 4),
                "accuracy": round(acc, 4),
                "catastrophic_flip_rate": round(cat, 4),
                "avg_yager_ignorance": round(ign, 4),
            }
            print(
                f"  {name:26s} | Brier={b:.4f} | Acc={acc:6.1%} | CatastrophicFail={cat:5.1%} | Ignorance={ign:.2f}"
            )

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_PATH}")


if __name__ == "__main__":
    run_stress_test()
