#!/usr/bin/env python3
"""SemEval 2027 Task 9 Subtask-1 submission helpers (stdlib only).

Official format (task site, Subtask 1 "System responses"): one file, one line
per paragraph, tab-separated `file-name<TAB>start<TAB>end<TAB>framing...`,
with the framing field left empty when no framing is detected. `start`/`end`
are the offsets supplied in the test participant file and must be echoed as-is.
The official trial gold writes NONE rows with a trailing tab
(`doc<TAB>start<TAB>end<TAB>`), which is what write_submission emits.
"""
from __future__ import annotations

import json
from pathlib import Path

from ct9_data import FRAMES14, FRAME_SET


def frames_from_probs(probs, threshold: float) -> list[frozenset[str]]:
    """Threshold per-frame probabilities (`probs[i][j]` aligned to FRAMES14)."""
    out: list[frozenset[str]] = []
    for row in probs:
        if len(row) != len(FRAMES14):
            raise ValueError(f"probability row has {len(row)} labels, expected {len(FRAMES14)}")
        out.append(frozenset(FRAMES14[j] for j, p in enumerate(row) if p > threshold))
    return out


def fuse_union_hi(probs, llm_preds, hi: float = 0.5) -> list[frozenset[str]]:
    """`LLM ∪ {frame : p > hi}` — the EN fusion `LLM | XLM-R@0.5` used on val."""
    if len(probs) != len(llm_preds):
        raise ValueError(f"length mismatch: {len(probs)} probs vs {len(llm_preds)} llm preds")
    out: list[frozenset[str]] = []
    for row, llm in zip(probs, llm_preds):
        if len(row) != len(FRAMES14):
            raise ValueError(f"probability row has {len(row)} labels, expected {len(FRAMES14)}")
        for f in llm:
            if f not in FRAME_SET:
                raise ValueError(f"unknown frame in LLM prediction: {f!r}")
        hi_set = frozenset(FRAMES14[j] for j, p in enumerate(row) if p > hi)
        out.append(frozenset(llm) | hi_set)
    return out


def write_submission(path: str | Path, paragraphs, preds) -> int:
    """Write official ST1 rows `doc<TAB>start<TAB>end<TAB>frames...` (LF).

    `paragraphs` need `.doc`, `.start`, `.end` (see ct9_data.TestParagraph);
    `preds` are per-paragraph frame iterables. Frame order is canonical
    (FRAMES14 order) for determinism. Returns number of lines written.
    """
    paragraphs = list(paragraphs)
    preds = list(preds)
    if len(paragraphs) != len(preds):
        raise ValueError(f"length mismatch: {len(paragraphs)} paragraphs vs {len(preds)} predictions")
    lines = []
    for p, fs in zip(paragraphs, preds):
        fs_set = set(fs)
        unknown = fs_set - FRAME_SET
        if unknown:
            raise ValueError(f"unknown frame(s) {sorted(unknown)} for {p.doc}[{p.start}:{p.end}]")
        ordered = [f for f in FRAMES14 if f in fs_set]
        lines.append("\t".join([p.doc, str(p.start), str(p.end), *(ordered or [""])]))
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")
    return len(lines)


def parse_submission(path: str | Path) -> list[tuple[str, int, int, tuple[str, ...]]]:
    """Parse a submission file into (doc, start, end, frames) tuples."""
    rows = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"blank line {lineno}")
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"line {lineno}: need at least doc/start/end, got {line[:80]!r}")
        doc, s, e = parts[0], parts[1], parts[2]
        frames = tuple(f for f in parts[3:] if f != "")
        rows.append((doc, int(s), int(e), frames))
    return rows


def write_run_meta(out_path: str | Path, meta: dict) -> Path:
    """Write `<out>.meta.json` sidecar (audit record: args, per-doc offset modes, counts)."""
    p = Path(str(out_path) + ".meta.json")
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return p


def validate_submission(submission_path: str | Path, participant_path: str | Path) -> list[str]:
    """Check a submission against the test participant file. Returns issues (empty = OK).

    Checks: line count; positional (doc, start, end) identity with the participant
    file; no duplicate rows; frames in FRAMES14 without duplicates; no blank lines.
    """
    issues: list[str] = []
    try:
        sub = parse_submission(submission_path)
    except ValueError as exc:
        return [f"submission parse error: {exc}"]
    try:
        part_rows = []
        for lineno, line in enumerate(Path(participant_path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(f"participant line {lineno}: {line[:80]!r}")
            part_rows.append((parts[0], int(parts[1]), int(parts[2])))
    except ValueError as exc:
        return [f"participant parse error: {exc}"]
    if len(sub) != len(part_rows):
        issues.append(f"line count {len(sub)} != participant rows {len(part_rows)}")
    seen: set[tuple[str, int, int]] = set()
    for idx, (row, pref) in enumerate(zip(sub, part_rows)):
        doc, s, e, frames = row
        if (doc, s, e) != pref:
            issues.append(f"line {idx + 1}: key {(doc, s, e)} != participant {pref}")
        key = (doc, s, e)
        if key in seen:
            issues.append(f"line {idx + 1}: duplicate key {key}")
        seen.add(key)
        if len(set(frames)) != len(frames):
            issues.append(f"line {idx + 1}: duplicate frame in {frames}")
        bad = [f for f in frames if f not in FRAME_SET]
        if bad:
            issues.append(f"line {idx + 1}: unknown frame(s) {bad}")
    return issues
