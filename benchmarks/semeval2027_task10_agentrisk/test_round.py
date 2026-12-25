#!/usr/bin/env python3
"""AgentRisk test-window pre-flight gates (GPT final review gates T01-T03, T05).

T01 freeze    : write tracked test_config.json (model, backend, variants, ensemble rules,
                prompt hashes, code hashes) and refuse drift afterwards.
T02 plan      : size calls / quota windows for the actual test split.
T03 resume    : bind config fingerprint + input-id hash + stage1 artifact hash across
                resume windows (called by run_dev_via_omp.py).
T05 validate  : final submission gate (coverage, uniqueness, label validity, zero ERROR).

Usage:
  python test_round.py freeze
  python test_round.py plan --split test          # or --n 143 before data release
  python test_round.py validate --split test --backend omp-flash [--emit]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE                      # data/ + results/ live here (patched in tests)
CONFIG_PATH = HERE / "test_config.json"

MODEL = "minimax-code-cn/DeepSeek-Flash"
VARIANT_SLOTS = ["default_pv2", "default_fs9", "high_fs9", "default_drv"]
STEPS_PER_VARIANT = ["zs", "fs", "fshi", "drv"]
CODE_FILES = ["assemble.py", "llm_agentrisk.py", "llm_agentrisk_fs.py",
              "llm_agentrisk_drv.py", "run_dev_via_omp.py"]
DEFAULT_WINDOW_CALLS = 520

ENSEMBLE = {
    "sev": "median(v2,fs9,hi)",
    "vote_k": 2,
    "domains_voters": ["v2", "fs9", "hi"],
    "domains_fallback": "fs9",
    "drivers_voters": ["fs9", "hi", "drv"],
    "drivers_fallback": "hi",
    "max_labels": 2,
}
VARIANTS = {
    "zs": {"checkpoint_slot": "default_pv2", "prompt": "v2", "effort": "default"},
    "fs": {"checkpoint_slot": "default_fs9", "prompt": "fs9", "effort": "default"},
    "fshi": {"checkpoint_slot": "high_fs9", "prompt": "fs9", "effort": "high"},
    "drv": {"checkpoint_slot": "default_drv", "prompt": "drv", "effort": "default"},
}
THINKING_MAP = {"default": "low", "high": "high"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _prompt_hashes() -> dict:
    import llm_agentrisk
    import llm_agentrisk_drv
    import llm_agentrisk_fs
    return {
        "v2": sha256_text(llm_agentrisk.SYSTEM_V2),
        "fs9": sha256_text(llm_agentrisk_fs.FS_SYSTEM + "\n" + json.dumps(list(llm_agentrisk_fs.FS_IDS))),
        "drv": sha256_text(llm_agentrisk_drv.DRV_SYSTEM + "\n" + json.dumps(list(llm_agentrisk_drv.FS_IDS))),
    }


def _code_hashes() -> dict:
    out = {}
    for name in CODE_FILES + ["test_round.py"]:
        p = HERE / name
        if p.exists():
            out[name] = sha256_file(p)
    return out


def _vocab_sha() -> dict | None:
    doms, drvs = set(), set()
    found = False
    for name in ("train", "dev"):
        rows = load_data(name)
        if rows is None:
            continue
        found = True
        for r in rows:
            doms.update(r.get("risk_domains") or [])
            drvs.update(r.get("risk_drivers") or [])
    if not found:
        return None
    return {"domains": sha256_text(json.dumps(sorted(doms))),
            "drivers": sha256_text(json.dumps(sorted(drvs)))}


def _git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(HERE),
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unversioned"
    except OSError:
        return "unversioned"


def freeze(freeze_commit: str | None = None) -> dict:
    cfg = {
        "version": 2,
        "model": MODEL,
        "backend": "omp-flash",
        "thinking_map": THINKING_MAP,
        "variants": VARIANTS,
        "ensemble": ENSEMBLE,
        "window_calls": DEFAULT_WINDOW_CALLS,
        "prompt_hashes": _prompt_hashes(),
        "code_hashes": _code_hashes(),
        "vocab_sha256": _vocab_sha(),
        "git_commit": _git_commit(),
        "freeze_commit": freeze_commit,
    }
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    return cfg


def check_config() -> list[str]:
    """Return drift descriptions; empty list means the tree matches the frozen config."""
    if not CONFIG_PATH.exists():
        return [f"T01: frozen config missing ({CONFIG_PATH.name}) — run `test_round.py freeze` first"]
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    errors = []
    cur_p = _prompt_hashes()
    for k, v in cfg.get("prompt_hashes", {}).items():
        if cur_p.get(k) != v:
            errors.append(f"prompt {k} changed since freeze")
    cur_c = _code_hashes()
    for k, v in cfg.get("code_hashes", {}).items():
        if cur_c.get(k) != v:
            errors.append(f"code {k} changed since freeze")
    for key, const in (("model", MODEL), ("backend", "omp-flash"), ("thinking_map", THINKING_MAP),
                       ("variants", VARIANTS), ("ensemble", ENSEMBLE)):
        if cfg.get(key) != const:
            errors.append(f"frozen {key} differs from code constants (runtime override or stale config)")
    return errors


def config_fingerprint() -> str:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return sha256_text(json.dumps(cfg, sort_keys=True, separators=(",", ":")))


def load_data(split: str) -> list[dict]:
    p = WORK / f"data/{split}.jsonl"
    if not p.exists():
        return None
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_ids(split: str):
    rows = load_data(split)
    if rows is None:
        return None
    return {r["example_id"] for r in rows}


def ids_sha256(ids) -> str:
    return sha256_text("\n".join(sorted(ids)))


def plan(split: str, n: int | None = None, window: int | None = None) -> dict:
    ids = load_ids(split) if n is None else None
    if n is None:
        if ids is None:
            raise SystemExit(f"T02: data/{split}.jsonl not present — wait for release or pass --n")
        n = len(ids)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    window_calls = window or cfg.get("window_calls", DEFAULT_WINDOW_CALLS)
    per_variant = {s: n for s in STEPS_PER_VARIANT}
    total = sum(per_variant.values())
    windows = max(1, math.ceil(total / window_calls))
    if windows == 1:
        window_plan = [f"python run_dev_via_omp.py --split {split} --steps all"]
    else:
        window_plan = [f"python run_dev_via_omp.py --split {split} --steps zs,fs,fshi,stage1",
                       f"python run_dev_via_omp.py --split {split} --steps all"]
        for extra in range(windows - 2):
            window_plan.append(f"python run_dev_via_omp.py --split {split} --steps all  # window {extra + 3}: resume ERROR rows only")
    return {"split": split, "n": n, "per_variant_calls": per_variant, "total_calls": total,
            "window_calls": window_calls, "windows_needed": windows, "window_plan": window_plan}


def _state_path(split: str) -> Path:
    return WORK / f"results/test_state_{split}.json"


def _data_file(split: str) -> Path:
    return WORK / f"data/{split}.jsonl"


def _ckpt_path(split: str, slot: str, backend: str = "omp-flash") -> Path:
    return WORK / f"results/llm_agentrisk_{backend}_effort-{slot}_{split}.json"


def resume_check(split: str) -> dict:
    """T03: verify/init the resume identity state (config, input ids). Raises SystemExit on drift."""
    errors = check_config()
    if errors:
        raise SystemExit("T01/T03 refusing: " + "; ".join(errors))
    ids = load_ids(split)
    if ids is None:
        raise SystemExit(f"T03: data/{split}.jsonl missing — cannot verify input identity")
    ident = {"config_fingerprint": config_fingerprint(), "data_ids_sha256": ids_sha256(ids),
             "data_file_sha256": sha256_file(_data_file(split))}
    p = _state_path(split)
    if p.exists():
        st = json.loads(p.read_text(encoding="utf-8"))
        for key, val in ident.items():
            if st.get(key) != val:
                raise SystemExit(f"T03 refusing: {key} mismatch (state={st.get(key)} now={val}) — do not mix rounds")
        return st
    existing = [slot for slot in VARIANT_SLOTS if _ckpt_path(split, slot).exists()]
    if existing and split == "test":
        raise SystemExit(f"T03 refusing: test split initialization found pre-existing checkpoint(s) {existing} — "
                         "bind newly generated checkpoints only")
    st = {"split": split, **ident, "stage1_sha256": None, "checkpoints": {}, "pending_checkpoints": []}
    for slot in existing:  # dev-legacy baseline adoption only
        st["checkpoints"][slot] = {"sha256": sha256_file(_ckpt_path(split, slot)), **{
            k: ident[k] for k in ("config_fingerprint", "data_file_sha256", "data_ids_sha256")}}
    p.write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8", newline="\n")
    return st


def mark_step_started(split: str, state: dict, slot: str) -> None:
    """Record that the runner is about to (over)write `slot`'s checkpoint, so an interrupted
    step can be adopted on the next launch without opening the door to foreign checkpoints."""
    pending = state.setdefault("pending_checkpoints", [])
    if slot not in pending:
        pending.append(slot)
    _state_path(split).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")


def bind_checkpoints(split: str, state: dict, backend: str = "omp-flash", refresh: bool = False) -> dict:
    """Bind every existing checkpoint file to the frozen identity (config + dataset hashes).
    First sighting records sha256. On launch (refresh=False) any file/identity change raises
    SystemExit; after a runner step inside the same process refresh=True updates the sha256
    (legitimate append) while still refusing identity mismatches."""
    ident = {"config_fingerprint": state["config_fingerprint"],
             "data_file_sha256": state["data_file_sha256"],
             "data_ids_sha256": state["data_ids_sha256"]}
    bindings = state.setdefault("checkpoints", {})
    for slot in VARIANT_SLOTS:
        p = _ckpt_path(split, slot, backend)
        if not p.exists():
            continue
        cur = sha256_file(p)
        rec = bindings.get(slot)
        if rec is not None:
            for k, v in ident.items():
                if rec.get(k) != v:
                    raise SystemExit(f"T03 refusing: checkpoint {p.name} binding {k} mismatch")
            if rec.get("sha256") != cur:
                if not refresh:
                    raise SystemExit(f"T03 refusing: checkpoint {p.name} changed since binding "
                                     f"({str(rec.get('sha256'))[:12]} -> {cur[:12]})")
                rec["sha256"] = cur
        else:
            pending = state.get("pending_checkpoints") or []
            if slot not in pending:
                raise SystemExit(f"T03 refusing: checkpoint {p.name} is not bound to this run "
                                 "(no binding and no pending step marker) — foreign checkpoint")
            bindings[slot] = {"sha256": cur, **ident}
        pending = state.get("pending_checkpoints") or []
        if slot in pending:
            pending.remove(slot)
            state["pending_checkpoints"] = pending
    _state_path(split).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")
    return state


def record_stage1(split: str, state: dict) -> str:
    p = WORK / f"results/ensemble_stage1_{split}.json"
    if not p.exists():
        raise SystemExit(f"T03: stage1 artifact missing after stage1 step ({p.name})")
    state["stage1_sha256"] = sha256_file(p)
    _state_path(split).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")
    return state["stage1_sha256"]


def verify_stage1(split: str, state: dict) -> None:
    p = WORK / f"results/ensemble_stage1_{split}.json"
    if not p.exists():
        raise SystemExit(f"T03: stage1 artifact missing for drv/final ({p.name})")
    h = sha256_file(p)
    recorded = state.get("stage1_sha256")
    if recorded and recorded != h:
        raise SystemExit(f"T03 refusing: stage1 artifact changed since resume state ({recorded[:12]} -> {h[:12]})")
    if not recorded:
        state["stage1_sha256"] = h
        _state_path(split).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")


def _vocab(split: str):
    doms, drvs = set(), set()
    for name in ("train", "dev", split):
        rows = load_data(name)
        if rows is None:
            continue
        for r in rows:
            doms.update(r.get("risk_domains") or [])
            drvs.update(r.get("risk_drivers") or [])
    if not doms and not drvs:
        return None, None
    return doms, drvs


def validate(split: str, backend: str = "omp-flash", emit: bool = False) -> dict:
    """T05: submission gate. Returns {"ok": bool, "errors": [...], ...}."""
    errors = []
    ids = load_ids(split)
    if ids is None:
        raise SystemExit(f"T05: data/{split}.jsonl missing — cannot verify expected ids")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    if backend != cfg.get("backend"):
        errors.append(f"backend argument '{backend}' differs from frozen config backend '{cfg.get('backend')}'")
    state_p = _state_path(split)
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else None
    p = WORK / f"results/ensemble_{split}.json"
    if not p.exists():
        return {"ok": False, "errors": [f"missing {p.name}"], "n": 0, "split": split, "backend": backend}
    rows = json.loads(p.read_text(encoding="utf-8"))
    rids = [r["id"] for r in rows]
    dup = sorted({i for i in rids if rids.count(i) > 1})
    if dup:
        errors.append(f"duplicate ids in ensemble: {dup[:5]}")
    missing = sorted(ids - set(rids))
    extra = sorted(set(rids) - ids)
    if missing:
        errors.append(f"missing ids: {len(missing)} (e.g. {missing[:5]})")
    if extra:
        errors.append(f"unexpected ids: {len(extra)} (e.g. {extra[:5]})")
    dom_vocab, drv_vocab = _vocab(split)
    if dom_vocab is None or drv_vocab is None:
        errors.append("vocabulary unavailable: data/train.jsonl and/or data/dev.jsonl missing (T05 fails closed)")
    else:
        frozen_vocab = cfg.get("vocab_sha256")
        if not frozen_vocab:
            errors.append("vocabulary not frozen in test_config.json (T05 fails closed)")
        else:
            cur_vocab = _vocab_sha()
            if cur_vocab != frozen_vocab:
                errors.append("vocabulary changed since freeze (current hash != frozen vocab_sha256)")
    for r in rows:
        rid = r.get("id")
        g = r.get("gold") or {}
        pr = r.get("pred") or {}
        if split == "test" and any(g.get(k) is not None for k in ("sev", "domains", "drivers")):
            errors.append(f"{rid}: gold must be null on test split")
        sev = pr.get("sev")
        if isinstance(sev, bool) or not isinstance(sev, int) or not (1 <= sev <= 5):
            errors.append(f"{rid}: sev invalid ({sev!r})")
        for key, vocab in (("domains", dom_vocab), ("drivers", drv_vocab)):
            vals = pr.get(key)
            if not isinstance(vals, list) or not (1 <= len(vals) <= 2) or not all(isinstance(v, str) for v in vals):
                errors.append(f"{rid}: {key} invalid ({vals!r})")
            elif vocab is not None:
                bad = [v for v in vals if v not in vocab]
                if bad:
                    errors.append(f"{rid}: {key} labels outside vocabulary: {bad}")
    if state is None:
        errors.append(f"T03 state missing ({state_p.name}) — checkpoints are not bound to the frozen run")
    for slot in VARIANT_SLOTS:
        cp = _ckpt_path(split, slot, backend)
        if not cp.exists():
            errors.append(f"checkpoint missing: {cp.name}")
            continue
        if state is not None:
            rec = (state.get("checkpoints") or {}).get(slot)
            if rec is None:
                errors.append(f"checkpoint {cp.name} has no T03 binding")
            else:
                if rec.get("sha256") != sha256_file(cp):
                    errors.append(f"checkpoint {cp.name} sha256 differs from its T03 binding")
                for k in ("config_fingerprint", "data_file_sha256", "data_ids_sha256"):
                    if state.get(k) != rec.get(k):
                        errors.append(f"checkpoint {cp.name} binding {k} differs from state")
        crows = json.loads(cp.read_text(encoding="utf-8"))
        cids = {r.get("id") for r in crows}
        if cids != ids:
            errors.append(f"checkpoint {cp.name} id set mismatch ({len(cids)} vs {len(ids)})")
        n_err = sum(1 for r in crows if str(r.get("raw", "")).startswith("ERROR"))
        if n_err:
            errors.append(f"checkpoint {cp.name} has {n_err} ERROR rows")
    emitted = None
    if emit and not errors:
        emitted = WORK / f"results/submission_{split}.json"
        sub = [{"id": r["id"], "risk_severity": r["pred"]["sev"],
                "risk_domains": r["pred"]["domains"], "risk_drivers": r["pred"]["drivers"]} for r in rows]
        emitted.write_text(json.dumps(sub, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"ok": not errors, "errors": errors, "n": len(rows), "split": split,
            "backend": backend, "emitted": str(emitted) if emitted else None}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_freeze = sub.add_parser("freeze")
    p_freeze.add_argument("--freeze-commit", default=None)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--split", default="test")
    p_plan.add_argument("--n", type=int, default=None)
    p_plan.add_argument("--window", type=int, default=None)
    p_val = sub.add_parser("validate")
    p_val.add_argument("--split", default="test")
    p_val.add_argument("--backend", default="omp-flash")
    p_val.add_argument("--emit", action="store_true")
    args = ap.parse_args()
    if args.cmd == "freeze":
        cfg = freeze(freeze_commit=getattr(args, "freeze_commit", None))
        print(f"[T01] frozen -> {CONFIG_PATH.name} (commit {cfg['git_commit']}, freeze_commit {cfg['freeze_commit']})")
    elif args.cmd == "plan":
        print(json.dumps(plan(args.split, n=args.n, window=args.window), indent=1))
    elif args.cmd == "validate":
        rep = validate(args.split, backend=args.backend, emit=args.emit)
        print(json.dumps(rep, indent=1))
        sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
