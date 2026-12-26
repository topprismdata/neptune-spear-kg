"""Package AgentRisk ST1/2a/2b predictions in the official combined format.

Reads an ensemble JSON (rows of {id, pred:{sev, domains, drivers}}), writes
predictions.jsonl (one row per example with example_id/risk_severity/
risk_domains/risk_drivers) and a submission ZIP containing exactly that one
file at the root — the layout the Codabench ingestion and the kit's
evaluate.py expect (see starting_kit/st12ab/README.txt).

Gates (GPT review P1-KIT-01/02, gpt_reply7):
- every record is validated against the pinned official
  starting_kit/st12ab/prediction.schema.json contract: required fields,
  severity strictly int 1-5 (bool excluded), canonical vocabulary membership
  (labels.json), array cardinality 1-2 and uniqueness;
- --against data/<split>.jsonl is hard-required: the packaged example_id set
  must equal the official split's id set exactly, ids unique;
- the written ZIP is re-opened and its contents re-validated before exit.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

KIT_DIR = Path(__file__).parent / "starting_kit" / "st12ab"
SEVERITY_VOCAB = {"Minimal", "Low", "Moderate", "High", "Critical"}


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf8"))


def validate_row(row: dict, domains_vocab: set, drivers_vocab: set) -> None:
    eid = row.get("example_id")
    if not isinstance(eid, str) or not eid:
        raise SystemExit(f"[pack] bad example_id {eid!r}")
    for field in ("risk_severity", "risk_domains", "risk_drivers"):
        if field not in row:
            raise SystemExit(f"[pack] row {eid}: missing required field {field}")
    sev = row["risk_severity"]
    # strict integer typing: bool is an int subclass in Python and must fail
    if isinstance(sev, bool) or not isinstance(sev, int) or not 1 <= sev <= 5:
        raise SystemExit(f"[pack] row {eid}: severity {sev!r} outside official schema (int 1-5, no bool)")
    for name, values, vocab in (
        ("risk_domains", row["risk_domains"], domains_vocab),
        ("risk_drivers", row["risk_drivers"], drivers_vocab),
    ):
        if not isinstance(values, list) or not 1 <= len(values) <= 2:
            raise SystemExit(f"[pack] row {eid}: {name} {values!r} violates cardinality 1-2")
        if len(set(values)) != len(values):
            raise SystemExit(f"[pack] row {eid}: {name} has duplicates")
        for v in values:
            if v not in vocab:
                raise SystemExit(f"[pack] row {eid}: {name} label {v!r} not in official vocabulary")


def combined_rows(ensemble_path: Path, expected_ids: set | None = None) -> list[dict]:
    rows = json.loads(ensemble_path.read_text(encoding="utf8"))
    if not rows:
        raise SystemExit(f"[pack] no rows in {ensemble_path}")
    labels = _load_json(KIT_DIR / "labels.json")
    domains_vocab = set(labels["risk_domains"])
    drivers_vocab = set(labels["risk_drivers"])
    out = []
    seen: set = set()
    for r in rows:
        pred = r.get("pred") or {}
        missing = [k for k in ("sev", "domains", "drivers") if k not in pred]
        if missing:
            raise SystemExit(f"[pack] row {r.get('id')} missing pred fields {missing}")
        eid = str(r["id"])
        if eid in seen:
            raise SystemExit(f"[pack] duplicate example_id {eid}")
        seen.add(eid)
        row = {
            "example_id": eid,
            "risk_severity": pred["sev"],
            "risk_domains": list(pred["domains"]),
            "risk_drivers": list(pred["drivers"]),
        }
        validate_row(row, domains_vocab, drivers_vocab)
        out.append(row)
    if expected_ids is not None:
        got = {r["example_id"] for r in out}
        if got != expected_ids:
            miss = sorted(expected_ids - got)[:5]
            extra = sorted(got - expected_ids)[:5]
            raise SystemExit(
                f"[pack] id set mismatch vs official split: missing {miss}… ({len(expected_ids - got)}), "
                f"extra {extra}… ({len(got - expected_ids)})"
            )
    return out


def split_ids(data_path: Path) -> set:
    ids = set()
    with data_path.open(encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(str(_load_json_line(line).get("example_id")))
    return ids


def _load_json_line(line: str) -> dict:
    return json.loads(line)


def write_and_revalidate(rows: list[dict], out_dir: Path, label: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"predictions_{label}.jsonl"
    with jsonl_path.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    zip_path = out_dir / f"submission_{label}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(jsonl_path, arcname="predictions.jsonl")
    # P1-KIT-02: re-open the actual ZIP and re-validate its contents
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if names != ["predictions.jsonl"]:
            raise SystemExit(f"[pack] zip layout wrong: {names}")
        if z.getinfo("predictions.jsonl").file_size > 50 * 1024 * 1024:
            raise SystemExit("[pack] zip payload exceeds 50 MiB")
        back = [json.loads(line) for line in z.read("predictions.jsonl").decode("utf8").splitlines() if line.strip()]
    labels = _load_json(KIT_DIR / "labels.json")
    for r in back:
        validate_row(r, set(labels["risk_domains"]), set(labels["risk_drivers"]))
    if {r["example_id"] for r in back} != {r["example_id"] for r in rows}:
        raise SystemExit("[pack] zip round-trip changed the id set")
    return jsonl_path, zip_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ensemble", help="results/ensemble_{split}.json")
    ap.add_argument("--against", required=True, help="official split file (data/<split>.jsonl with example_id)")
    ap.add_argument("--out-dir", default="submissions", help="output directory")
    ap.add_argument("--label", default="dev", help="file label, e.g. dev or test")
    args = ap.parse_args()

    expected = split_ids(Path(args.against))
    rows = combined_rows(Path(args.ensemble), expected_ids=expected)
    jsonl_path, zip_path = write_and_revalidate(rows, Path(args.out_dir), args.label)
    print(f"[pack] {len(rows)} rows == official split ({len(expected)} ids) -> {jsonl_path}")
    print(f"[pack] zip re-validated (single root predictions.jsonl, round-trip OK) -> {zip_path}")


if __name__ == "__main__":
    main()
