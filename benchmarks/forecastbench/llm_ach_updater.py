#!/usr/bin/env python3
"""ONSO v4.3 Pluggable LLM + Turing-Good Deciban ACH Posterior Updater.
Instead of asking an LLM to hallucinate a raw probability directly, this module:
1. Starts from the calibrated ONSO v4.3 statistical prior (prior_p).
2. Prompts any OpenAI-compatible LLM (OpenAI / DeepSeek / OpenRouter / Gemini) to extract
   structured supporting & refuting evidence items with NATO Admiralty ratings (A1-F6).
3. Applies bounded Turing-Good Log-Likelihood Ratio (Deciban) updating around logit(prior_p),
   guarding against LLM overconfidence while capturing real-time news & structural signals."""

import math

RELIABILITY_WEIGHT = {"A": 1.0, "B": 0.85, "C": 0.70, "D": 0.40, "E": 0.15, "F": 0.30}
CREDIBILITY_WEIGHT = {"1": 1.0, "2": 0.85, "3": 0.65, "4": 0.35, "5": 0.10, "6": 0.25}


def logit(p):
    p = max(1e-4, min(1.0 - 1e-4, p))
    return math.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def fuse_prior_with_ach_evidence(prior_p, evidence_items, max_shift_logit=1.8, mode="forensic"):
    """Pure function: updates log-odds(prior_p) using Admiralty-weighted Turing-Good LLR.

    Modes:
      - 'forensic': Asymmetric Popperian falsification (contradicts=2.2 vs supports=1.4),
        ideal for counterterrorism/fraud attribution where one hard falsifier refutes a hypothesis.
      - 'forecast': Symmetric Turing-Good LLR (supports=1.5, contradicts=1.5),
        eliminating systematic downward bias on symmetric binary forecasting benchmarks.
    """
    base_z = logit(prior_p)
    delta_z = 0.0
    sup_k = 1.5 if mode == "forecast" else 1.4
    con_k = 1.5 if mode == "forecast" else 2.2
    for item in evidence_items:
        code = str(item.get("admiralty", "C3")).upper()
        rel = RELIABILITY_WEIGHT.get(code[:1], 0.30)
        cred = CREDIBILITY_WEIGHT.get(code[1:2], 0.25)
        diag = max(0.05, min(1.0, float(item.get("diagnosticity", 0.5))))
        w = rel * cred * diag

        direction = item.get("direction", "supports")
        if direction == "supports":
            delta_z += math.log(1.0 + w * sup_k)
        elif direction == "contradicts":
            delta_z -= math.log(1.0 + w * con_k)

    clamped_delta = max(-max_shift_logit, min(max_shift_logit, delta_z))
    post_p = max(0.01, min(0.99, sigmoid(base_z + clamped_delta)))
    decibans = round(10.0 * (clamped_delta / math.log(10.0)), 2)
    return {"prior_p": round(prior_p, 4), "posterior_p": round(post_p, 4), "delta_db": decibans}


if __name__ == "__main__":
    # Offline deterministic smoke test
    sample_ev = [
        {"direction": "contradicts", "admiralty": "B1", "diagnosticity": 0.85, "summary": "Official central bank minutes ruled out rate cut"},
        {"direction": "supports", "admiralty": "C3", "diagnosticity": 0.40, "summary": "Analyst speculation on cooling CPI"},
    ]
    out = fuse_prior_with_ach_evidence(0.50, sample_ev)
    print("[LLM-ACH Smoke Test]", out)
