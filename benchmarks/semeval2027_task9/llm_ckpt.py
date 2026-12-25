#!/usr/bin/env python3
"""Resume-safe LLM checkpoint loading shared by Task9 runners.

Rules:
- ERROR rows (`raw` starts with "ERROR") are never treated as done, so a rerun retries them.
- duplicate ids in the checkpoint raise ValueError (corruption must not silently collapse).
- optional valid_predicate filters malformed records (task-specific).
"""
from __future__ import annotations

import json
from pathlib import Path


def load_done_ckpt(path, required_keys=("id", "gold", "pred"), valid_predicate=None):
    p = Path(path)
    if not p.exists():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    seen = set()
    for r in rows:
        if not isinstance(r, dict) or not all(k in r for k in required_keys):
            raise ValueError(f"malformed checkpoint record in {p.name}: missing required keys")
        rid = str(r["id"])
        if rid in seen:
            raise ValueError(f"duplicate id in checkpoint {p.name}: {rid}")
        seen.add(rid)
        if str(r.get("raw", "")).startswith("ERROR"):
            continue
        if valid_predicate is not None and not valid_predicate(r):
            continue
        out[rid] = r
    return out
