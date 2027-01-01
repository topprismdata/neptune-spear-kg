#!/usr/bin/env python3
"""ForecastBench round auto-run: wait for the official question set, then generate the
round's forecast sets and validate them (official wiki §4.1/§4.2/§6.1).

Sets produced for the round `<YYYY-MM-DD>` (FRI-approved team `ONSO-Research`,
anonymous number 221 — see FRI approval email 2026-12-31):

  * public   : `<due>.ONSO-Research.1.json`      -> hybrid mode (model `ONSO-v4.4-Hybrid`)
  * anonymous: `<due>.anonymous-221.2.json`      -> stat mode   (neutral model name
    `--anon-model` default `DSE-v4.4`, never containing the org name; wiki §6.1 forbids
    the `model` field from de-anonymizing anonymous submissions)

The question set is published at 00:00 UTC on the due date (may lag a few minutes).
This script polls GitHub raw until the `<round>-llm.json` parses with a non-empty
`questions` list, then runs the submitter CLI twice (stat first — fast; then hybrid —
LLM ACH, ~30-40 min) and verifies the 5-key schema of both outputs.

Upload (GCS bucket folder from the FRI email) is a separate step — done by the agent
through the browser relay GCS console, or by the user.

Usage:
  python3 fb_round_auto.py --round 2027-01-03 --anon 221
  python3 fb_round_auto.py --round 2026-12-20 --skip-hybrid   # dry rehearsal
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

FB_DIR = Path(__file__).resolve().parent
RAW_DIR = FB_DIR / "raw"
SUBS_DIR = FB_DIR / "submissions"
SUBMITTER = FB_DIR / "submit_forecastbench_v44.py"
QS_URL = ("https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets"
          "/main/datasets/question_sets/{round}-llm.json")
REQUIRED_KEYS = ["forecasts", "model", "model_organization", "organization", "question_set"]


def log(msg):
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z] {msg}", flush=True)


def submission_paths(due, org="ONSO-Research", anon=221, public_set=1, anon_set=2):
    """Official wiki §4.1 / §6.1 file naming for the two sets this script produces."""
    return {
        "public": SUBS_DIR / f"{due}.{org}.{public_set}.json",
        "anonymous": SUBS_DIR / f"{due}.anonymous-{anon}.{anon_set}.json",
    }


def valid_question_set(path):
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(doc.get("questions")) and bool(doc.get("forecast_due_date"))


def wait_for_question_set(round_date, poll_s, max_wait_min):
    path = RAW_DIR / f"questions_{round_date}.json"
    if valid_question_set(path):
        log(f"question set already present: {path}")
        return path
    url = QS_URL.format(round=round_date)
    deadline = time.time() + max_wait_min * 60
    attempt = 0
    while True:
        attempt += 1
        tmp = path.with_suffix(".json.tmp")
        rc = subprocess.call(["curl", "-sSL", "-m", "60", "-o", str(tmp), url])
        if rc == 0 and valid_question_set(tmp):
            tmp.replace(path)
            log(f"question set published (attempt {attempt}): {path} ({path.stat().st_size} bytes)")
            return path
        log(f"attempt {attempt}: question set not published yet (curl rc={rc})")
        if time.time() >= deadline:
            raise SystemExit(f"TIMEOUT: {url} not available after {max_wait_min} min")
        time.sleep(poll_s)


def run_generation(cli_args, expected_path):
    cmd = [sys.executable, str(SUBMITTER)] + cli_args
    log("RUN " + " ".join(cmd))
    t0 = time.time()
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    if rc != 0 or not expected_path.is_file():
        log(f"FAILED rc={rc} in {dt:.1f}s (expected {expected_path.name})")
        return None
    doc = json.loads(expected_path.read_text(encoding="utf-8"))
    if sorted(doc.keys()) != REQUIRED_KEYS:
        log(f"FAILED schema keys {sorted(doc.keys())} != {REQUIRED_KEYS}")
        return None
    log(f"OK {expected_path.name}: organization={doc['organization']!r} model={doc['model']!r} "
        f"forecasts={len(doc['forecasts'])} ({dt:.1f}s)")
    return expected_path


def main():
    ap = argparse.ArgumentParser(description="ForecastBench round auto-run")
    ap.add_argument("--round", required=True, help="forecast due date YYYY-MM-DD (round date)")
    ap.add_argument("--anon", type=int, default=221, help="FRI-assigned anonymous number")
    ap.add_argument("--org", default="ONSO-Research")
    ap.add_argument("--public-model", default="ONSO-v4.4",
                    help="model field becomes '<name>-Hybrid' for the public set")
    ap.add_argument("--anon-model", default="DSE-v4.4",
                    help="neutral model name for the anonymous set ('<name>-Stat'); "
                         "must NOT contain the org name (wiki §6.1)")
    ap.add_argument("--poll-seconds", type=int, default=120)
    ap.add_argument("--max-wait-minutes", type=int, default=720)
    ap.add_argument("--skip-hybrid", action="store_true", help="dry rehearsal: stat set only")
    args = ap.parse_args()

    due = args.round
    paths = submission_paths(due, args.org, args.anon)

    qs = wait_for_question_set(due, args.poll_seconds, args.max_wait_minutes)
    q_doc = json.loads(qs.read_text(encoding="utf-8"))
    if q_doc.get("forecast_due_date") != due:
        log(f"WARNING: question set forecast_due_date={q_doc.get('forecast_due_date')!r} != {due!r}")

    # 1) anonymous stat set (fast, no LLM calls)
    anon_path = run_generation(
        ["--round", due, "--mode", "stat", "--set-number", "2",
         "--anonymous-number", str(args.anon), "--model", args.anon_model],
        paths["anonymous"])

    # 2) public hybrid set (LLM ACH — the ablation winner)
    pub_path = None
    if not args.skip_hybrid:
        pub_path = run_generation(
            ["--round", due, "--mode", "hybrid", "--set-number", "1",
             "--org", args.org, "--model", args.public_model],
            paths["public"])

    status = {
        "round": due,
        "generated_at_utc": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z",
        "anonymous": str(anon_path) if anon_path else None,
        "public_hybrid": str(pub_path) if pub_path else None,
    }
    status_path = SUBS_DIR / f"fb_round_{due}_STATUS.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    log(f"STATUS: {json.dumps(status)}")

    ok = bool(anon_path) and (args.skip_hybrid or bool(pub_path))
    if not ok:
        log("INCOMPLETE — re-run the failed mode (see log above)")
        return 1
    log("ALL GENERATED — upload both files to the GCS bucket folder (browser relay) "
        "before 23:59:59 UTC")
    return 0


if __name__ == "__main__":
    sys.exit(main())
