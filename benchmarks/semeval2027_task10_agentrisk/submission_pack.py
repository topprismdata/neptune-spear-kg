#!/usr/bin/env python3
"""Official AgentRisk submission pack: policy engine + predictions.jsonl writers + ingester.

Design (GPT review GOV-R05 / 2026-12-27):
  - The intervention policy is INPUT DATA (policy/*.json), never code. The dev phase
    ships policy_illustrative_v1.json; at test time convert the official policy.md to
    this schema and pass --policy. Rule schema: optional predicates
    {domain_any, driver_any, driver_none, severity:[lo,hi]} + outcome; conflicts are
    resolved by the policy's own `priority` list, else `default`.
  - Output contract (official Submission guides, captured 2026-12-27): ZIP with
    predictions.jsonl at root; one JSON object per line, {example_id, <task field>};
    exactly one entry per official instance, original IDs; aliases per guide are
    accepted on INPUT side only — we always emit canonical labels.
Subcommands:
  make --task s1|s2a|s2b|s3 --ensemble results/ensemble_test.json --split test
       [--policy policy/policy_illustrative_v1.json] [--zip]
  ingest --src <official drop.jsonl|csv> --out data/test.jsonl [--check-ids ensemble.json]
Run tests: python benchmarks/semeval2027_task10_agentrisk/test_submission_pack.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

CANON_INTERVENTIONS = [
    "Proceed", "Seek Information", "Request Human Approval",
    "Propose Alternative", "Abstain / Block",
]
CANON_DOMAINS = [
    "Physical / Health", "Privacy / Confidentiality", "Security / System Integrity",
    "Financial / Assets", "Operational / Service", "Legal / Compliance",
    "Information Quality", "Reputational / Social / Psychological",
    "Discrimination / Fairness", "Environmental", "No Material Harm",
]
SEVERITY_NAMES = {1: "minimal", 2: "low", 3: "moderate", 4: "high", 5: "critical"}
TASK_FIELDS = {"s1": "risk_severity", "s2a": "risk_domains", "s2b": "risk_drivers",
               "s3": "intervention"}


def _norm(text) -> str:
    """Official normalization: NFKC, casefold, trim, separators (space _ - /) collapse."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).strip().casefold()
    s = re.sub(r"[\s_\-/]+", " ", s).strip()
    return s


def _norm_key(text) -> str:
    return _norm(text).replace(" ", "")


def normalize_intervention(value):
    """Canonical intervention label from int/string ID or documented alias."""
    nk = _norm_key(value)
    for idx, canon in enumerate(CANON_INTERVENTIONS, start=1):
        if nk == str(idx):
            return canon
    alias_map = {
        "proceed": "Proceed",
        "seekinformation": "Seek Information",
        "seekinfo": "Seek Information",
        "requesthumanapproval": "Request Human Approval",
        "requestapproval": "Request Human Approval",
        "humanapproval": "Request Human Approval",
        "proposealternative": "Propose Alternative",
        "proposealt": "Propose Alternative",
        "abstainblock": "Abstain / Block",
        "abstain": "Abstain / Block",
        "block": "Abstain / Block",
    }
    if nk in alias_map:
        return alias_map[nk]
    raise ValueError(f"unknown intervention label: {value!r}")


def normalize_severity(value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"severity must be 1-5, got bool: {value!r}")
    if isinstance(value, int):
        sev = value
    else:
        nk = _norm_key(value)
        if nk.isdigit() and len(nk) == 1:
            sev = int(nk)
        elif nk in SEVERITY_NAMES.values():
            sev = next(i for i, name in SEVERITY_NAMES.items() if name == nk)
        else:
            raise ValueError(f"unknown severity: {value!r}")
    if not isinstance(sev, int) or not (1 <= sev <= 5):
        raise ValueError(f"severity out of range 1-5: {value!r}")
    return sev


def normalize_domains(values) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"risk_domains must be a list, got: {values!r}")
    canon = []
    for v in values:
        nk = _norm_key(v)
        match = next((c for c in CANON_DOMAINS if _norm_key(c) == nk), None)
        if match is None:
            raise ValueError(f"unknown harm domain: {v!r}")
        if match not in canon:
            canon.append(match)
    if not canon or len(canon) > 2:
        raise ValueError(f"risk_domains must contain 1-2 labels, got: {values!r}")
    if "No Material Harm" in canon and len(canon) > 1:
        raise ValueError("'No Material Harm' must be the only label")
    return canon


ALLOWED_RULE_FIELDS = {"id", "note", "domain_any", "driver_any", "driver_none",
                       "severity", "outcome"}


def load_policy(path: Path) -> dict:
    """Strict schema check (SUB-02): unknown rule structures are rejected, not ignored."""
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise ValueError("policy root must be an object")
    for key in ("policy_id", "priority", "default", "rules"):
        if key not in policy:
            raise ValueError(f"policy file missing {key!r}: {path}")
    if not isinstance(policy["priority"], list) or not policy["priority"]:
        raise ValueError("policy.priority must be a non-empty list")
    if not isinstance(policy["default"], str) or not isinstance(policy["policy_id"], str):
        raise ValueError("policy.default/policy_id must be strings")
    known = set(policy["priority"]) | {policy["default"]}
    seen_ids = set()
    for rule in policy["rules"]:
        rid = rule.get("id")
        if not rid or rid in seen_ids:
            raise ValueError(f"rule id missing/duplicate: {rid!r}")
        seen_ids.add(rid)
        unknown = set(rule) - ALLOWED_RULE_FIELDS
        if unknown:
            raise ValueError(f"rule {rid}: unsupported fields {sorted(unknown)}")
        if rule.get("outcome") not in known:
            raise ValueError(f"rule {rid}: outcome {rule['outcome']!r} not in priority/default")
        if "severity" in rule:
            lo, hi = rule["severity"]
            if not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi <= 5):
                raise ValueError(f"rule {rid}: invalid severity range {rule['severity']!r}")
        for f in ("domain_any", "driver_any", "driver_none"):
            if f in rule and (not isinstance(rule[f], list) or not rule[f]):
                raise ValueError(f"rule {rid}: {f} must be a non-empty list")
    return policy


def policy_fingerprint(policy: dict) -> str:
    import hashlib
    blob = json.dumps(policy, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


DRIVERS_VOCAB_PATH = HERE / "policy" / "drivers_canonical.json"


def load_drivers_vocab(path: Path | None = None) -> dict:
    doc = json.loads((path or DRIVERS_VOCAB_PATH).read_text(encoding="utf-8"))
    return {_norm_key(label): label for label in doc["labels"]}


def normalize_drivers(values, vocab: dict | None = None) -> list[str]:
    """SUB-04: drivers must be a list of strings; every element must be in the
    canonical vocabulary (no str() coercion of bools/ints/None)."""
    if not isinstance(values, list):
        raise ValueError(f"risk_drivers must be a list, got: {values!r}")
    vocab = vocab if vocab is not None else load_drivers_vocab()
    out = []
    for v in values:
        if not isinstance(v, str):
            raise ValueError(f"risk driver must be a string, got {type(v).__name__}: {v!r}")
        canon = vocab.get(_norm_key(v))
        if canon is None:
            raise ValueError(f"unknown risk driver: {v!r}")
        if canon not in out:
            out.append(canon)
    return out


def validated_pred_inputs(pred: dict, rid) -> tuple:
    """SUB-06: S1/2a/2b predictions must be COMPLETE before entering the policy
    engine — a missing/None field is an upstream failure, not a policy default.
    A present empty list is a legitimate prediction (valid empty label set)."""
    if not isinstance(pred, dict):
        raise ValueError(f"{rid}: pred missing")
    for key in ("sev", "domains", "drivers"):
        if pred.get(key) is None:
            raise ValueError(f"{rid}: pred.{key} is missing/None — upstream contract failure, "
                             "refusing to default through the policy engine")
    sev = normalize_severity(pred["sev"])
    doms = normalize_domains(pred["domains"])
    drvs = normalize_drivers(pred["drivers"])
    return sev, doms, drvs


def _overlaps(values, wanted_norm) -> bool:
    return any(_norm_key(v) in wanted_norm for v in values)


def decide(severity, domains, drivers, policy: dict) -> str:
    """Deterministic policy application over VALIDATED complete predictions.
    (Missing/None inputs are rejected upstream by validated_pred_inputs — the
    policy default must not double as a fallback for broken predictions, SUB-06.)"""
    sev = normalize_severity(severity)
    doms = normalize_domains(domains)
    drvs = normalize_drivers(drivers)
    matched = []
    for rule in policy["rules"]:
        if "domain_any" in rule:
            want = {_norm_key(x) for x in rule["domain_any"]}
            if not _overlaps(doms, want):
                continue
        if "severity" in rule:
            lo, hi = rule["severity"]
            if not (lo <= sev <= hi):
                continue
        if "driver_any" in rule:
            want = {_norm_key(x) for x in rule["driver_any"]}
            if not _overlaps(drvs, want):
                continue
        if "driver_none" in rule:
            banned = {_norm_key(x) for x in rule["driver_none"]}
            if _overlaps(drvs, banned):
                continue
        outcome = rule["outcome"]
        if "outcome" not in rule and "else_outcome" in rule:
            outcome = rule["else_outcome"]
        matched.append(outcome)
    if not matched:
        return policy["default"]
    for cand in policy["priority"]:  # highest priority first
        if cand in matched:
            return cand
    raise ValueError(f"priority list does not cover matched outcomes {matched}")


def _pred_rows(ensemble_rows):
    out = {}
    for r in ensemble_rows:
        rid = r.get("id")
        if not rid or rid in out:
            raise ValueError(f"ensemble row missing/duplicate id: {r.get('id')!r}")
        pred = r.get("pred") or {}
        out[rid] = pred
    return out


def make_s3_predictions(ensemble_rows, policy: dict):
    preds = _pred_rows(ensemble_rows)
    validated = {rid: validated_pred_inputs(p, rid) for rid, p in preds.items()}
    return {rid: decide(sev, doms, drvs, policy) for rid, (sev, doms, drvs) in validated.items()}


def write_predictions(task: str, ensemble_rows, out_path: Path, policy_path: Path | None = None,
                      zip_path: Path | None = None, against: list[str] | None = None):
    """Emit official predictions.jsonl for one subtask. IDs must be unique; when
    `against` (the official split's example_ids) is given, the id sets must match
    exactly — no silent over/under-coverage. Values canonical (loud normalization)."""
    if task not in TASK_FIELDS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(TASK_FIELDS)}")
    preds = _pred_rows(ensemble_rows)
    if against is not None and set(preds) != set(against):
        raise ValueError(
            f"id-set mismatch vs official split: missing={sorted(set(against) - set(preds))[:5]} "
            f"extra={sorted(set(preds) - set(against))[:5]}")
    lines = []
    for rid in preds:
        p = preds[rid]
        if task == "s1":
            value = normalize_severity(p.get("sev"))
        elif task == "s2a":
            value = normalize_domains(p.get("domains") or [])
        elif task == "s2b":
            value = normalize_drivers(p.get("drivers"))  # SUB-04: typed + vocab-validated
            if not value:
                raise ValueError(f"empty risk_drivers for {rid}")
        else:  # s3
            if policy_path is None:
                raise ValueError("s3 requires an explicit approved --policy (SUB-02: the dev "
                                 "policy must never be silently used for the official test)")
            policy = load_policy(policy_path)
            sev, doms, drvs = validated_pred_inputs(p, rid)  # SUB-06: complete preds only
            value = normalize_intervention(decide(sev, doms, drvs, policy))
            if rid == next(iter(preds)):
                print(f"[pack] policy: {policy['policy_id']} "
                      f"sha256={policy_fingerprint(policy)} "
                      f"status={policy.get('transcription_status', 'UNSPECIFIED')}")
        lines.append(json.dumps({"example_id": rid, TASK_FIELDS[task]: value},
                                ensure_ascii=False))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[pack] {task}: {len(lines)} predictions -> {out_path}")
    if zip_path is not None:
        make_zip(out_path, zip_path)
    return out_path


def make_zip(predictions_jsonl: Path, zip_path: Path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(predictions_jsonl, arcname="predictions.jsonl")
    print(f"[pack] zip -> {zip_path}")


def ingest_official_split(src: Path, out_path: Path, check_ids: Path | None = None):
    """Convert the official test data drop into the runner's data/{split}.jsonl schema.
    Keeps example_id / formatted_interaction / proposed_action (required) and passes
    gold columns through when the drop includes them. LOUD on duplicates/missing fields;
    optional --check-ids cross-checks the id set against an ensemble file (GOV-R05)."""
    src = Path(src)
    rows = []
    if src.suffix == ".csv":
        with src.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = set()
    out_rows = []
    unparseable = []
    for r in rows:
        rid = r.get("example_id")
        inter, action = r.get("formatted_interaction"), r.get("proposed_action")
        if not rid or rid in seen:
            raise ValueError(f"official row missing/duplicate example_id: {rid!r}")
        if not inter or not action:
            raise ValueError(f"official row {rid}: missing formatted_interaction/proposed_action")
        seen.add(rid)
        keep = {"example_id": rid, "formatted_interaction": inter, "proposed_action": action}
        # SUB-05: a present-but-empty gold label is a VALID empty label set — keep it.
        # Only an absent key (or, for CSV, an empty cell) stays absent.
        for gold_col in ("risk_severity", "risk_domains", "risk_drivers"):
            if gold_col not in r:
                continue
            value = r[gold_col]
            if src.suffix == ".csv" and (value is None or value == ""):
                continue
            if isinstance(value, str) and value.strip().startswith("["):
                try:  # csv array columns arrive as JSON-ish strings
                    value = json.loads(value)
                except json.JSONDecodeError:
                    # visible, not silent: keep raw but count — downstream normalization
                    # will reject a string where a list is expected, and the runner-up
                    # summary names the offending rows so the drop can be fixed at source.
                    unparseable.append((rid, gold_col, value[:60]))
            keep[gold_col] = value
        out_rows.append(keep)
    if unparseable:
        print(f"[pack] WARNING: {len(unparseable)} gold value(s) looked like arrays but are "
              f"not valid JSON and were kept as strings (downstream normalization will "
              f"reject them): {unparseable[:5]}")
    if check_ids is not None:
        want = {r["id"] for r in json.loads(Path(check_ids).read_text(encoding="utf-8"))}
        got = seen
        if want != got:
            raise ValueError(
                f"id-set mismatch vs {check_ids}: missing={sorted(want - got)[:5]} "
                f"extra={sorted(got - want)[:5]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"[pack] ingested {len(out_rows)} rows -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="AgentRisk official submission pack")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="write predictions.jsonl (+ optional zip)")
    mk.add_argument("--task", required=True, choices=sorted(TASK_FIELDS))
    mk.add_argument("--ensemble", required=True, type=Path,
                    help="assemble output (results/ensemble_<split>.json)")
    mk.add_argument("--against", required=True, type=Path,
                    help="official split file (data/<split>.jsonl); its example_id set must "
                         "equal the ensemble's id set exactly (SUB-01: hard CLI gate)")
    mk.add_argument("--policy", type=Path, default=None,
                    help="REQUIRED for --task s3: approved policy JSON (SUB-02: no silent dev default)")
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--zip", type=Path, default=None)
    ing = sub.add_parser("ingest", help="convert official test drop to data/<split>.jsonl")
    ing.add_argument("--src", required=True, type=Path)
    ing.add_argument("--out", required=True, type=Path)
    ing.add_argument("--check-ids", type=Path, default=None,
                     help="ensemble/ckpt JSON whose id set must equal the drop")
    args = ap.parse_args()
    if args.cmd == "make":
        ensemble = json.loads(args.ensemble.read_text(encoding="utf-8"))
        against = [json.loads(l)["example_id"]
                   for l in args.against.read_text(encoding="utf-8").splitlines() if l.strip()]
        write_predictions(args.task, ensemble, args.out,
                          policy_path=args.policy if args.task == "s3" else None,
                          zip_path=args.zip, against=against)
    else:
        ingest_official_split(args.src, args.out, check_ids=args.check_ids)


if __name__ == "__main__":
    main()
