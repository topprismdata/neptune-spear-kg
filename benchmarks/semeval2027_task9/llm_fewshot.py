#!/usr/bin/env python3
"""LLM few-shot scorer for Task 9 ST1 (EN) — weak-frame targeted prompt.

Adds (a) one-line definitions of all 14 framings, (b) 8 worked examples drawn
from the training documents (never the val documents), one per weak frame
(External_regulation_and_reputation, Morality, Fairness_and_equality,
Policy_prescription_and_evaluation, Capacity_and_resources, Quality_of_life),
plus a multi-frame example, and (c) an explicit instruction to not under-assign
the rare framings.

Usage:
  python3 llm_fewshot.py --split val  [--concurrency 3]
  python3 llm_fewshot.py --split full [--concurrency 3]
  python3 llm_fewshot.py --split sample [--n 300]   # same 300-sample as zero-shot baseline
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct9_data import FRAMES14, load_annotations  # noqa: E402
from ct9_metrics import format_report, multilabel_scores  # noqa: E402
from llm_zeroshot import parse_frames, stratified_sample  # noqa: E402
from train_st1 import doc_stratified_split, load_en  # noqa: E402

HERE = Path(__file__).resolve().parent

FRAME_GLOSSES = """- Economic: costs, benefits, financial implications, markets, jobs, trade.
- Capacity_and_resources: availability/lack of physical, human or financial resources; numbers of people, money, places, capacity of governments/institutions to handle an issue.
- Morality: right vs wrong, ethics, moral condemnation, human suffering judged morally, religious values.
- Fairness_and_equality: justice, fairness, discrimination, equal treatment, unequal distribution of rights or opportunities.
- Legality_Constitutionality_and_jurisprudence: law, legality, courts, legal procedures, rights, constitutionality, jurisprudence.
- Policy_prescription_and_evaluation: proposals, recommendations, plans; evaluation/criticism of whether a policy is working.
- Crime_and_punishment: crime, arrests, investigations, prosecutions, trials, sentencing, crime rates.
- Security_and_defense: military, threats to safety/sovereignty, borders, conflict, defense, protection.
- Health_and_safety: public health, disease, injuries, accidents, safety measures, health care.
- Quality_of_life: effects on daily life, well-being, living conditions, children/families, community life, lifestyle.
- Cultural_identity: culture, traditions, language, identity, values, customs, heritage.
- Public_opinion: polls, public reactions, protests, demonstrations, media sentiment, public debate.
- Political: parties, politicians, elections, governments, political decisions and processes.
- External_regulation_and_reputation: actions/reports of international organizations and foreign governments; international standing, image, reputation of a country or organization; compliance with outside standards."""

FEWSHOT = [
    ("The United Nations estimated in a report this week that half a million refugees have returned to Syria since the fall of dictator Bashar Assad, with another million expected to follow by the end of this year. Over 6 million people fled Syria during the brutal civil war that began in 2011, creating one of the world’s largest refugee crises.",
     ["External_regulation_and_reputation"]),
    ("\"I was sobbing, asking them, ‘Why do you want me to leave my house?’ My baby is upstairs, just let me get my baby please,’\" Ayat Abdullah, 30, said according to the Associated Press, \"They gave us seven minutes. I brought my children, thank God. Nothing else.\" she added.",
     ["Morality"]),
    ("Victories in London were supposed to set Ms Cunningham up as the main contender to Labour’s Sir Sadiq Khan for the mayoral election of 2028. But Ms Cunningham reflected that Labour and the Greens had managed to capitalise on the immigration debate in describing Reform as “racist”.",
     ["Fairness_and_equality"]),
    ("A White House official told Reuters that the guidance was not final. “There are ongoing conversations on how to most effectively conduct operations in Minnesota,” the official said. “No guidance should be considered final until it is officially issued.”",
     ["Policy_prescription_and_evaluation"]),
    ("He reiterated: “Anyone who does not have a permanent residence permit will have to leave Germany in the foreseeable future.” Of the roughly 1 million Syrians currently in the country, several hundred thousand do not have a permanent right to stay, including around 300,000 people holding subsidiary protection status, according to Bild.",
     ["Capacity_and_resources"]),
    ("“The resumption of the war is again robbing them of their childhood. The war has turned Gaza into a “no land” for children. This is a stain on our common humanity,” he warned.",
     ["Quality_of_life"]),
    ("The spokesperson for Civil Defense in Gaza Mahmoud Bassal reported that the death toll in the Gaza Strip has risen to 111 since the announcement of the ceasefire agreement, including 28 children, with at least 264 others injured.",
     ["Health_and_safety", "Crime_and_punishment"]),
]


def build_prompt(text: str) -> str:
    ex = "\n\n".join(
        f'Paragraph: """{t}"""\nJSON array: {json.dumps(lbl)}' for t, lbl in FEWSHOT
    )
    return f"""You are a news-framing analyst. Classify which framing(s) each paragraph expresses.

The 14 possible framings and their meanings:
{FRAME_GLOSSES}

Rules:
- Return ONLY a JSON array of framing names, e.g. ["Economic"] or ["Health_and_safety", "Crime_and_punishment"] or [] if no framing applies.
- 0 to 2 framings maximum.
- Choose framings explicitly present in the text, not implied.
- Do NOT miss the rarer framings: External_regulation_and_reputation, Morality, Fairness_and_equality, Policy_prescription_and_evaluation, Quality_of_life, Capacity_and_resources are frequently under-assigned even when clearly expressed.

Worked examples:
{ex}

Paragraph:
\"\"\"{text}\"\"\"

JSON array:"""


def call_llm_fs(text: str, model: str, base_url: str, api_key: str, effort: str | None, timeout: int = 180) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": build_prompt(text[:1200])}],
        "temperature": 0.0,
        "max_tokens": 1500,
    }
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "full", "sample"], default="val")
    ap.add_argument("--n", type=int, default=300, help="sample size (for --split sample)")
    ap.add_argument("--effort", default=None, help="reasoning_effort: none|low|high (default: platform default)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--tag", default="ds-flash")
    args = ap.parse_args()

    env = {}
    with open(HERE.parent.parent / ".env") as fh:
        for line in fh:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    model, base_url, api_key = env["ONSO_FORECAST_MODEL"], env["ONSO_LLM_BASE_URL"], env["ONSO_LLM_API_KEY"]

    paras = load_en(HERE)
    _, val_paras, val_docs = doc_stratified_split(paras)
    idx_of = {id(p): i for i, p in enumerate(paras)}
    if args.split == "val":
        picks = [idx_of[id(p)] for p in val_paras]
    elif args.split == "full":
        picks = list(range(len(paras)))
    else:
        picks = stratified_sample(paras, args.n)

    effort_tag = args.effort or "default"
    ckpt_path = HERE / f"results/llm_fewshot_{args.tag}_effort-{effort_tag}_{args.split}.json"
    ckpt_path.parent.mkdir(exist_ok=True)
    done: dict[str, dict] = {}
    if ckpt_path.exists():
        done = {d["id"]: d for d in json.loads(ckpt_path.read_text())}
    todo = [i for i in picks if str(i) not in done]
    print(f"[llm-fs] split={args.split} sample={len(picks)} done={len(done)} todo={len(todo)} model={model} effort={effort_tag}", flush=True)

    def work(i: int):
        p = paras[i]
        for attempt in range(3):
            try:
                reply = call_llm_fs(p.text, model, base_url, api_key, args.effort)
                return {"id": str(i), "gold": sorted(p.frames), "pred": sorted(parse_frames(reply)), "raw": reply[:200]}
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    return {"id": str(i), "gold": sorted(p.frames), "pred": [], "raw": f"ERROR: {e}"}
                time.sleep(5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for k, rec in enumerate(ex.map(work, todo), 1):
            done[rec["id"]] = rec
            if k % 25 == 0 or k == len(todo):
                ckpt_path.write_text(json.dumps(list(done.values()), indent=1))
                rate = k / (time.time() - t0) * 60
                print(f"[llm-fs] {k}/{len(todo)} ({rate:.1f}/min)", flush=True)

    ids = [str(i) for i in picks]
    gold = [frozenset(done[i]["gold"]) for i in ids if i in done]
    pred = [frozenset(done[i]["pred"]) for i in ids if i in done]
    s = multilabel_scores(gold, pred)
    report = {"fewshot": s, "n": len(ids),
              "error_rate": sum(1 for i in ids if done[i]["raw"].startswith("ERROR")) / len(ids)}
    (ckpt_path.parent / (ckpt_path.stem + "_scores.json")).write_text(json.dumps(report, indent=1))
    print(format_report(s, f"LLM few-shot ({args.tag}, effort={effort_tag}, split={args.split}, n={len(ids)})"))
    print(f"error rate: {report['error_rate']:.1%}")


if __name__ == "__main__":
    main()
