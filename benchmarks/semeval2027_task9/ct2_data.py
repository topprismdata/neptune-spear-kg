#!/usr/bin/env python3
"""SemEval 2027 Task 9 - Subtask 2 (Framing in Images) data loaders.

Format (subtask-2-annotations.txt and participant files), tab-separated:
    image_name \t frame1[\tframe2...]
An empty frame list means "None" (the official scorer maps it to the None class).

Layout under data/full-data/:
    6_training-final-training-data/{L}/subtask-2-annotations.txt
    6_training-final-training-data/{L}/raw-documents/<image>   (+ same-stem .txt article)
    3_dev-set-nov-release/{L}/subtask-2a-participant.txt        image list, Sub 2a
    3_dev-set-nov-release/{L}/subtask-2b-participant.txt        image list, Sub 2b
    3_dev-set-nov-release/{L}/subtask-1-annotations-for-subtask-2b-participant.txt
    5_dev-russian-release/RU/...                                 RU dev lives separately
"""
from __future__ import annotations

import random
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
NONE = "None"


def _rows(path: str | Path) -> list[list[str]]:
    """TAB rows; strips BOM, CRLF and surrounding whitespace; skips blank lines."""
    out: list[list[str]] = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split("\t")]
        out.append(fields)
    return out


def load_annotations(path: str | Path) -> list[dict]:
    """Parse a subtask-2 annotation file -> [{image, frames}]."""
    out = []
    for fields in _rows(path):
        image = fields[0]
        frames = tuple(sorted({f for f in fields[1:] if f}))
        out.append({"image": image, "frames": frames})
    return out


def load_participant(path: str | Path) -> list[str]:
    """Participant file: one image file name per line."""
    return [fields[0] for fields in _rows(path) if fields[0]]


def doc_of(image: str) -> str:
    """Article doc id == image file stem (EN_M_TRAIN_19.jpg -> EN_M_TRAIN_19)."""
    return Path(image).stem


def load_st2b_text_frames(path: str | Path) -> dict[str, frozenset[str]]:
    """Gold text framings that accompany the 2b participant: doc, start, end, frames..."""
    out: dict[str, set[str]] = {}
    for fields in _rows(path):
        doc = Path(fields[0]).stem  # the file writes "<doc>.txt"; image stems have no suffix
        frames = out.setdefault(doc, set())
        for f in fields[3:]:  # fields[1] and fields[2] are char offsets
            if f and f != "-":
                frames.add(f)
    return {doc: frozenset(v) for doc, v in out.items()}


def load_st2b_text_frames_seq(path: str | Path) -> dict[str, list[tuple[str, ...]]]:
    """Same file as load_st2b_text_frames but keeps one frames-tuple per row (paragraph order)."""
    out: dict[str, list[tuple[str, ...]]] = {}
    for fields in _rows(path):
        doc = Path(fields[0]).stem
        frames = tuple(sorted({f for f in fields[3:] if f and f != "-"}))
        out.setdefault(doc, []).append(frames)
    return out


def load_st1_text_frames(lang: str, data_root: str | Path) -> dict[str, list[tuple[str, ...]]]:
    """ST1 training annotations -> {doc stem: [frames per annotation row (paragraph order)]}."""
    p = train_root(lang, data_root) / "subtask-1-annotations.txt"
    out: dict[str, list[tuple[str, ...]]] = {}
    for fields in _rows(p):
        doc = Path(fields[0]).stem
        frames = tuple(sorted({f for f in fields[3:] if f and f != "-"}))
        out.setdefault(doc, []).append(frames)
    return out


def text_frame_context(paras: list[tuple[str, ...]]) -> str:
    """One-line-per-item context string for the gold text framings of an article's paragraphs."""
    from collections import Counter

    cnt: Counter = Counter()
    for p in paras:
        for f in p:
            cnt[f] += 1
    if not cnt:
        return "none annotated (every paragraph is annotated as having no framing)"
    top = ", ".join(f"{f} (x{n})" for f, n in cnt.most_common())
    seq = " | ".join("+".join(p) if p else "-" for p in paras[:24])
    return f"- Frame counts: {top}\n- Paragraph sequence: {seq}"


def text_ctx_block(seq: list[tuple[str, ...]]) -> str:
    """Prompt block carrying the gold text framings of an article (Subtask 2b input)."""
    return (
        "Gold-standard text framings of this article's paragraphs (context ONLY — the image may "
        "reflect these framings or convey a different one):\n" + text_frame_context(seq)
    )


def dev_root(lang: str, data_root: str | Path) -> Path:
    """Directory holding the dev-release folder for a language (RU is separate)."""
    root = Path(data_root)
    if lang == "RU":
        return root / "5_dev-russian-release" / "RU"
    return root / "3_dev-set-nov-release" / lang


def train_root(lang: str, data_root: str | Path) -> Path:
    return Path(data_root) / "6_training-final-training-data" / lang


def load_st2_train(lang: str, data_root: str | Path) -> list[dict]:
    """Training annotations with resolved image / article paths."""
    tdir = train_root(lang, data_root)
    raw = tdir / "raw-documents"
    rows = load_annotations(tdir / "subtask-2-annotations.txt")
    for r in rows:
        r["doc"] = doc_of(r["image"])
        r["image_path"] = str(raw / r["image"])
        r["text_path"] = str(raw / (r["doc"] + ".txt"))
    return rows


def load_dev_participant(lang: str, variant: str, data_root: str | Path,
                         dev_dir: str | Path | None = None) -> list[dict]:
    """Dev/test participant list for variant '2a' or '2b' with image / text paths.

    `dev_dir` overrides the language dev-release directory (e.g. an official test
    drop laid out like the dev release: participant txt + raw-documents/).
    """
    droot = Path(dev_dir) if dev_dir is not None else dev_root(lang, data_root)
    raw = droot / "raw-documents"
    images = load_participant(droot / f"subtask-{variant}-participant.txt")
    rows = []
    for image in images:
        doc = doc_of(image)
        r = {
            "image": image,
            "doc": doc,
            "image_path": str(raw / image),
            "text_path": str(raw / (doc + ".txt")),
        }
        if variant == "2b":
            seq = load_st2b_text_frames_seq(
                droot / "subtask-1-annotations-for-subtask-2b-participant.txt"
            ).get(doc, [])
            r["text_frames_seq"] = seq
            r["text_frames"] = tuple(sorted({f for fr in seq for f in fr}))
        rows.append(r)
    return rows


def split_by_doc(rows: list[dict], val_frac: float = 0.2, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Doc-level split (all images of a doc stay on one side)."""
    docs = sorted({r["doc"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(docs)
    n_val = max(1, int(round(len(docs) * val_frac)))
    val_docs = set(docs[:n_val])
    train = [r for r in rows if r["doc"] not in val_docs]
    val = [r for r in rows if r["doc"] in val_docs]
    return train, val
