#!/usr/bin/env python3
"""ONSO v4.3 Pluggable LLM + Turing-Good Deciban ACH Posterior Updater.
Instead of asking an LLM to hallucinate a raw probability directly, this module:
1. Starts from the calibrated ONSO v4.3 statistical prior (prior_p).
2. Prompts any OpenAI-compatible LLM (OpenAI / DeepSeek / OpenRouter / Gemini) to extract
   structured supporting & refuting evidence items with NATO Admiralty ratings (A1-F6).
3. Applies bounded Turing-Good Log-Likelihood Ratio (Deciban) updating around logit(prior_p),
   guarding against LLM overconfidence while capturing real-time news & structural signals."""

import json
import math
import os
import urllib.request

RELIABILITY_WEIGHT = {"A": 1.0, "B": 0.85, "C": 0.70, "D": 0.40, "E": 0.15, "F": 0.30}
CREDIBILITY_WEIGHT = {"1": 1.0, "2": 0.85, "3": 0.65, "4": 0.35, "5": 0.10, "6": 0.25}

SYSTEM_PROMPT = """You are an intelligence analyst operating under the ONSO v4.3 Admiralty + Popperian ACH protocol.
Given a forecasting question and its statistical prior, DO NOT guess a final probability directly.
Instead, output STRICT JSON with a list of 2 to 6 independent evidence items:
{
  "evidence": [
    {
      "direction": "supports" | "contradicts",
      "admiralty": "A1".."F6",
      "diagnosticity": 0.1..1.0,
      "summary": "concise factual reason"
    }
  ]
}
Prioritize high-diagnosticity falsifying evidence (Popperian Modus Tollens) and avoid double-counting."""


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


def query_llm_evidence(question_text, background_text, prior_p, model=None, base_url=None, api_key=None):
    """Calls any OpenAI-compatible chat completions endpoint via stdlib urllib (zero dependencies)."""
    api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = model or os.getenv("ONSO_FORECAST_MODEL") or "gpt-4o-mini"

    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question_text}\nStatistical Prior: {prior_p:.3f}\nBackground: {background_text[:1200]}",
            },
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return parsed.get("evidence", [])


if __name__ == "__main__":
    # Offline deterministic smoke test
    sample_ev = [
        {"direction": "contradicts", "admiralty": "B1", "diagnosticity": 0.85, "summary": "Official central bank minutes ruled out rate cut"},
        {"direction": "supports", "admiralty": "C3", "diagnosticity": 0.40, "summary": "Analyst speculation on cooling CPI"},
    ]
    out = fuse_prior_with_ach_evidence(0.50, sample_ev)
    print("[LLM-ACH Smoke Test]", out)
