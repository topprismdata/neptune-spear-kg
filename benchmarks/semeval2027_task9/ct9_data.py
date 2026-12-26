#!/usr/bin/env python3
"""SemEval 2027 Task 9 - Subtask 1 (Framing in Text) data loader.

Format (subtask-1-annotations-with-paragraphs.txt), tab-separated:
    doc_id \t char_start \t char_end \t frame1[\tframe2...] \t paragraph_text
`-` in the frame columns means no framing (NONE paragraph).

Taxonomy: 14 generic frames (labels.txt in each initial-training dir).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

FRAMES14 = [
    "Economic",
    "Capacity_and_resources",
    "Morality",
    "Fairness_and_equality",
    "Legality_Constitutionality_and_jurisprudence",
    "Policy_prescription_and_evaluation",
    "Crime_and_punishment",
    "Security_and_defense",
    "Health_and_safety",
    "Quality_of_life",
    "Cultural_identity",
    "Public_opinion",
    "Political",
    "External_regulation_and_reputation",
]
FRAME_SET = frozenset(FRAMES14)

_DOC_ID = re.compile(r"^EN_[MD]_(TRAIN|DEV|TEST)_\d+\.txt$")


@dataclass(frozen=True)
class Paragraph:
    doc: str
    start: int  # char offset into raw document
    end: int
    frames: tuple[str, ...]  # 0..2 frames; empty tuple = NONE
    text: str


def load_annotations(path: str | Path, lang_prefix: str | None = None) -> list[Paragraph]:
    """Parse an annotations-with-paragraphs file into Paragraph records."""
    out: list[Paragraph] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            raise ValueError(f"malformed line: {line[:80]!r}")
        doc, s, e = parts[0], int(parts[1]), int(parts[2])
        raw_frames, text = parts[3:-1], parts[-1]
        frames: list[str] = []
        for f in raw_frames:
            f = f.strip()
            if f and f != "-":
                if f not in FRAME_SET:
                    raise ValueError(f"unknown frame {f!r} on line {line[:60]!r}")
                frames.append(f)
        if lang_prefix and not doc.startswith(lang_prefix):
            continue
        out.append(Paragraph(doc, s, e, tuple(frames), text))
    return out


def load_lang_annotations(base: str | Path, lang: str) -> list[Paragraph]:
    """Load final-training annotations for one language (EN/BG/PT/RU).

    `base` is the benchmarks/semeval2027_task9 directory. Filters by `<LANG>_` doc prefix.
    """
    d = Path(base) / "data/full-data/6_training-final-training-data" / lang
    return load_annotations(d / "subtask-1-annotations-with-paragraphs.txt", lang_prefix=lang + "_")


def load_raw_documents(raw_dir: str | Path, newline: str | None = None) -> dict[str, str]:
    """Load raw .txt documents keyed by file name.

    newline=None uses Python text mode (universal newlines: CRLF -> LF).
    newline="" preserves CRLF on disk (needed for releases whose offsets are in
    the CRLF-preserving text, e.g. the trial data).
    """
    d = {}
    for p in Path(raw_dir).glob("*.txt"):
        if newline is None:
            d[p.name] = p.read_text(encoding="utf-8")
        else:
            with p.open(encoding="utf-8", newline=newline) as fh:
                d[p.name] = fh.read()
    return d


def verify_offsets(paras: list[Paragraph], docs: dict[str, str]) -> list[str]:
    """Sanity check: paragraph text matches raw document slice. Returns issues."""
    issues = []
    for p in paras:
        raw = docs.get(p.doc)
        if raw is None:
            issues.append(f"missing raw doc {p.doc}")
            continue
        slice_ = raw[p.start:p.end]
        if slice_ != p.text:
            issues.append(f"offset mismatch {p.doc}[{p.start}:{p.end}] ({len(slice_)} vs {len(p.text)} chars)")
    return issues


def resolve_true_offsets(paras: list[Paragraph], docs: dict[str, str]) -> list[tuple[Paragraph, int, int]]:
    """Return (paragraph, true_start, true_end) with offsets recomputed against raw text.

    Annotation offsets are inflated by +2 per preceding paragraph break (annotator
    counted ``\\r\\n\\r\\n`` separators; raw ``.txt`` files use ``\\n\\n``), so never
    slice raw documents with the annotation offsets. Instead we locate each
    paragraph text in its document with a monotonic forward search.
    """
    out: list[tuple[Paragraph, int, int]] = []
    last_end: dict[str, int] = {}
    for p in paras:
        raw = docs.get(p.doc)
        if raw is None:
            out.append((p, p.start, p.end))
            continue
        start = raw.find(p.text, last_end.get(p.doc, 0))
        if start < 0:  # fall back to global search
            start = raw.find(p.text)
        end = start + len(p.text) if start >= 0 else p.end
        last_end[p.doc] = max(last_end.get(p.doc, 0), end)
        out.append((p, start, end))
    return out


def to_multilabel(paras: list[Paragraph]) -> list[frozenset[str]]:
    """Convert to per-paragraph label sets (metrics input)."""
    return [frozenset(p.frames) for p in paras]


@dataclass(frozen=True)
class TestParagraph:
    """Unlabeled paragraph (dev/test release), ready for prediction.

    `start`/`end` are the offsets exactly as given in the participant file —
    these are what the submission must echo. `text` is the recovered paragraph
    text sliced from the raw document.
    """
    doc: str
    start: int
    end: int
    text: str


def parse_participant(path: str | Path) -> list[dict]:
    """Parse a `file-name<TAB>start<TAB>end` participant file into row dicts."""
    rows: list[dict] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"malformed participant line {lineno}: {line[:80]!r}")
        rows.append({"doc": parts[0], "ann_start": int(parts[1]), "ann_end": int(parts[2])})
    return rows


def recover_offsets(participant_path: str | Path) -> list[dict]:
    """Return [{doc, ann_start, ann_end, start, end}] with true (raw-txt) offsets.

    The dev release participant offsets are inflated: the annotator counted
    CRLF CRLF (4 chars) per paragraph break while raw text read in text mode
    normalizes line endings to LF LF (2 chars). Per paragraph before this one
    inside the same doc, subtract 2: true_start = ann_start - 2 * breaks_before.
    """
    rows = parse_participant(participant_path)
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    out = []
    for doc, rs in by_doc.items():
        rs.sort(key=lambda r: r["ann_start"])
        for i, r in enumerate(rs):
            shift = 2 * i
            r["start"] = max(0, r["ann_start"] - shift)
            r["end"] = r["start"] + (r["ann_end"] - r["ann_start"])
            out.append(r)
    return out


def _slice_ok(raw: str, s: int, e: int) -> bool:
    """Start-aligned paragraph slice: non-empty, does not start with whitespace,
    and begins right after whitespace (or at text start).

    The end boundary is intentionally not required: official trial gold slices
    can stop a char early (e.g. trailing `)` clipped), while a start misalignment
    (cutting into the first word) is the reliable signal of a wrong offset mode.
    """
    if s < 0 or e > len(raw) or e <= s:
        return False
    sl = raw[s:e]
    if not sl.strip() or sl[:1].isspace():
        return False
    if s > 0 and not raw[s - 1].isspace():
        return False
    return True


OFFSET_MODES = ("given", "raw", "recover")


def load_test_paragraphs(
    participant_path: str | Path,
    raw_dir: str | Path,
    lang_prefix: str | None = None,
    offset_mode: str = "auto",
) -> tuple[list[TestParagraph], dict[str, str]]:
    """Load unlabeled split paragraphs from a participant file + raw documents.

    Releases differ in offset convention (both observed in official files):
      - `given`   offsets are in the LF-normalized text (text mode read)
      - `raw`     offsets are in the CRLF-preserving text (newline="" read);
                  this is how the official trial annotation offsets are defined
      - `recover` dev-release convention: annotation offsets are inflated by
                  +2 per preceding paragraph break vs LF-normalized text
    `offset_mode="auto"` picks, per document, the mode with the most clean
    slices (ties prefer `given`). A slice is clean when it is non-empty, does
    not start with whitespace, and its start is a paragraph boundary (preceded
    by whitespace or at text start) — see `_slice_ok`, which deliberately
    relaxes the end boundary because official trial gold slices can stop a char
    early. If no mode makes every paragraph of a document clean, ValueError is
    raised — never silently return garbage text.
    Returns (paragraphs, {doc: chosen_mode}); TestParagraph.start/end echo the
    participant file offsets.
    """
    if offset_mode != "auto" and offset_mode not in OFFSET_MODES:
        raise ValueError(f"invalid offset_mode {offset_mode!r}")
    rows = parse_participant(participant_path)
    docs_lf = load_raw_documents(raw_dir)
    docs_raw = load_raw_documents(raw_dir, newline="")
    by_doc: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        by_doc.setdefault(r["doc"], []).append(idx)
    texts: list[str | None] = [None] * len(rows)
    chosen: dict[str, str] = {}
    modes = list(OFFSET_MODES) if offset_mode == "auto" else [offset_mode]
    for doc, idxs in by_doc.items():
        if doc not in docs_lf:
            raise ValueError(f"raw document missing for {doc!r} in {raw_dir}")
        order = sorted(idxs, key=lambda i: rows[i]["ann_start"])
        cand: dict[str, tuple[int, list[tuple[int, str]]]] = {}
        for mode in modes:
            raw = docs_raw[doc] if mode == "raw" else docs_lf[doc]
            pieces: list[tuple[int, str]] = []
            ok = 0
            for j, i in enumerate(order):
                r = rows[i]
                shift = 2 * j if mode == "recover" else 0
                s = r["ann_start"] - shift
                e = s + (r["ann_end"] - r["ann_start"])
                sl = raw[s:e] if 0 <= s < e <= len(raw) else ""
                pieces.append((i, sl))
                if _slice_ok(raw, s, e):
                    ok += 1
            cand[mode] = (ok, pieces)
        if offset_mode == "auto":
            mode = max(modes, key=lambda m: (cand[m][0], -OFFSET_MODES.index(m)))
        else:
            mode = offset_mode
        ok, pieces = cand[mode]
        if ok != len(order):
            raise ValueError(
                f"offset alignment failed for {doc!r}: {ok}/{len(order)} clean slices "
                f"in mode={mode} (tried {modes})"
            )
        prev_end = -1
        for i, sl in pieces:
            if rows[i]["ann_start"] < prev_end:
                raise ValueError(f"non-monotonic paragraph offsets in {doc}")
            prev_end = rows[i]["ann_end"]
            texts[i] = sl
        chosen[doc] = mode
    paras = [TestParagraph(r["doc"], r["ann_start"], r["ann_end"], t)
             for r, t in zip(rows, texts) if t is not None]
    if lang_prefix:
        paras = [p for p in paras if p.doc.startswith(lang_prefix)]
    return paras, chosen
