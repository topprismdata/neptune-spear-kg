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


def load_raw_documents(raw_dir: str | Path) -> dict[str, str]:
    """Load raw .txt documents keyed by file name."""
    d = {}
    for p in Path(raw_dir).glob("*.txt"):
        d[p.name] = p.read_text(encoding="utf-8")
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
