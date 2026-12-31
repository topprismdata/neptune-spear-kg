#!/usr/bin/env python3
"""Submit a Codabench zip via the HTTP API (no browser/relay needed).

Mirrors the site's upload flow (client.js create_dataset + create_submission):
  POST /api/datasets/ {type: submission, competition, file_name, file_size}
  PUT  <sassy_url>  (zip bytes)
  PUT  /api/datasets/completed/<key>/
  POST /api/submissions/ {data: key, phase: <current phase id>, tasks: [], ...}
  poll GET /api/submissions/<id>/ until Finished/Failed -> print scores

Works on both Codabench instances (artist.math.unipd.it and www.codabench.org).
Credentials come from the repo .env: CODABENCH_USER / CODABENCH_PASS.

Usage:
  python3 submit_codabench_api.py --base-url https://artist.math.unipd.it \
      --competition 8 --zip results/sub_st2a_dev_fs.zip
  ... --phase-id 16                # override the auto-picked Current phase
  ... --dry-run                    # login + can_make_submission only (burns nothing)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ENV_PATH = HERE.parent.parent / ".env"


def load_env() -> dict:
    env = {}
    for line in ENV_PATH.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            env[k] = v
    return env


def login(base: str, env: dict) -> requests.Session:
    s = requests.Session()
    r = s.get(f"{base}/accounts/login/", timeout=30)
    m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', r.text)
    if not m:
        raise RuntimeError("login page: csrf token not found")
    s.post(f"{base}/accounts/login/",
           data={"csrfmiddlewaretoken": m.group(1), "username": env["CODABENCH_USER"], "password": env["CODABENCH_PASS"]},
           headers={"Referer": f"{base}/accounts/login/"}, timeout=30)
    if "sessionid" not in s.cookies:
        raise RuntimeError("login failed (no sessionid cookie)")
    return s


def current_phase_id(s: requests.Session, base: str, comp: int) -> int:
    c = s.get(f"{base}/api/competitions/{comp}/", timeout=30).json()
    cur = [p["id"] for p in c.get("phases", []) if p.get("status") == "Current"]
    if not cur:
        raise RuntimeError(f"competition {comp}: no Current phase")
    return cur[0]


def submit(s: requests.Session, base: str, comp: int, zip_path: str, phase_id: int | None = None,
           poll_secs: int = 600, interval: int = 10) -> dict:
    H = {"X-CSRFToken": s.cookies.get("csrftoken"), "Referer": f"{base}/competitions/{comp}/"}
    pid = phase_id or current_phase_id(s, base, comp)
    can = s.get(f"{base}/api/can_make_submission/{pid}", timeout=30).json()
    if not can.get("can"):
        raise RuntimeError(f"cannot make submission: {can.get('reason')}")
    name = os.path.basename(zip_path)
    meta = {"type": "submission", "competition": comp, "file_name": name,
            "request_sassy_file_name": name, "file_size": os.path.getsize(zip_path)}
    ds = s.post(f"{base}/api/datasets/", json=meta, headers=H, timeout=60).json()
    with open(zip_path, "rb") as fh:
        up = s.put(ds["sassy_url"], data=fh, headers={"Content-Type": "application/zip"}, timeout=180)
    up.raise_for_status()
    comp_resp = s.put(f"{base}/api/datasets/completed/{ds['key']}/", headers=H, timeout=60)
    comp_resp.raise_for_status()
    sub = s.post(f"{base}/api/submissions/",
                 json={"data": ds["key"], "phase": pid, "fact_sheet_answers": None, "tasks": [],
                       "organization": None, "queue": None, "selected_groups": []},
                 headers=H, timeout=60)
    sub.raise_for_status()
    sid = sub.json()["id"]
    print(f"[codabench-api] submission id={sid} phase={pid} file={name}", flush=True)
    deadline = time.time() + poll_secs
    r = {}
    while time.time() < deadline:
        r = s.get(f"{base}/api/submissions/{sid}/", timeout=30).json()
        if r.get("status") in ("Finished", "Failed", "Cancelled") or r.get("scores"):
            break
        time.sleep(interval)
    out = {"id": sid, "status": r.get("status"), "scores": r.get("scores")}
    print("[codabench-api]", json.dumps(out, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://artist.math.unipd.it")
    ap.add_argument("--competition", type=int, required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--phase-id", type=int, default=None)
    ap.add_argument("--poll-secs", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    env = load_env()
    s = login(base, env)
    if args.dry_run:
        pid = args.phase_id or current_phase_id(s, base, args.competition)
        print("phase", pid, "can:", s.get(f"{base}/api/can_make_submission/{pid}", timeout=30).text[:200])
        return
    out = submit(s, base, args.competition, args.zip, args.phase_id, args.poll_secs)
    sys.exit(0 if out["status"] == "Finished" else 1)


if __name__ == "__main__":
    main()
