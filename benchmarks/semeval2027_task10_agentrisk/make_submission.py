"""Package AgentRisk ST1/2a/2b predictions in the official combined format.

Reads an ensemble JSON (rows of {id, pred:{sev, domains, drivers}}), writes
predictions.jsonl (one row per example with example_id/risk_severity/
risk_domains/risk_drivers) and a submission ZIP containing exactly that one
file at the root — the layout the Codabench ingestion and the kit's
evaluate.py expect (see starting_kit/st12ab/README.txt).
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def combined_rows(ensemble_path: Path) -> list[dict]:
    rows = json.loads(ensemble_path.read_text(encoding="utf8"))
    if not rows:
        raise SystemExit(f"[pack] no rows in {ensemble_path}")
    out = []
    for r in rows:
        pred = r.get("pred") or {}
        missing = [k for k in ("sev", "domains", "drivers") if k not in pred]
        if missing:
            raise SystemExit(f"[pack] row {r.get('id')} missing pred fields {missing}")
        sev = pred["sev"]
        if not isinstance(sev, int) or not 1 <= sev <= 5:
            raise SystemExit(f"[pack] row {r.get('id')} severity {sev!r} outside official schema (int 1-5)")
        domains, drivers = list(pred["domains"]), list(pred["drivers"])
        if not domains:
            raise SystemExit(f"[pack] row {r.get('id')} empty risk_domains violates official schema minItems:1")
        if len(domains) > 2 or len(set(domains)) != len(domains):
            raise SystemExit(f"[pack] row {r.get('id')} risk_domains {domains} violates official schema (1-2, unique)")
        if not drivers:
            raise SystemExit(f"[pack] row {r.get('id')} empty risk_drivers violates official schema minItems:1")
        out.append(
            {
                "example_id": str(r["id"]),
                "risk_severity": sev,
                "risk_domains": domains,
                "risk_drivers": drivers,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ensemble", help="results/ensemble_{split}.json")
    ap.add_argument("--out-dir", default="submissions", help="output directory")
    ap.add_argument("--label", default="dev", help="file label, e.g. dev or test")
    args = ap.parse_args()

    rows = combined_rows(Path(args.ensemble))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"predictions_{args.label}.jsonl"
    with jsonl_path.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    zip_path = out_dir / f"submission_{args.label}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(jsonl_path, arcname="predictions.jsonl")
    print(f"[pack] {len(rows)} rows -> {jsonl_path}")
    print(f"[pack] zip -> {zip_path} (single root predictions.jsonl)")


if __name__ == "__main__":
    main()
