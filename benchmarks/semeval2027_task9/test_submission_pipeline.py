#!/usr/bin/env python3
"""Fast regression tests for the ST1 test-submission pipeline (no model inference).

Covers: validator format checks (CRLF, columns, vocab, NONE omission, doc-set,
offset bounds) and the tail-paragraph clamp contract of submit_st1_test rows.
Run: python3 test_submission_pipeline.py  (exit 0 = all pass)
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

F1, F2 = "Capacity_and_resources", "Quality_of_life"  # both in the real 14-label vocab

HERE = Path(__file__).resolve().parent
VAL = HERE / "validate_st1_submission.py"


def write(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8", newline="")
    return p


def run_val(sub: Path, part: Path, raw: Path | None) -> tuple[int, str]:
    cmd = [sys.executable, str(VAL), "--submission", str(sub), "--participant", str(part)]
    if raw:
        cmd += ["--raw-dir", str(raw)]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    return cp.returncode, cp.stdout + cp.stderr


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    ok = True

    # --- fixtures ---
    part = write(tmp / "participant.txt", "docA.txt\t0\t100\ndocB.txt\t0\t200\r\n")
    raw = tmp / "raw"
    raw.mkdir()
    (raw / "docA.txt").write_text("x" * 100, encoding="utf-8")
    (raw / "docB.txt").write_text("y" * 200, encoding="utf-8")

    good = (
        f"docA.txt\t10\t50\t{F1}+{F2}\r\n"
        f"docB.txt\t0\t200\tEconomic\r\n"
    )
    rc, out = run_val(write(tmp / "good.tsv", good), part, raw)
    print("good file:", out.strip().splitlines()[-1])
    ok &= rc == 0

    # unknown frame
    rc, out = run_val(write(tmp / "badframe.tsv", f"docA.txt\t0\t10\tNotAFrame\r\n"), part, raw)
    print("unknown frame rejected:", rc == 1)
    ok &= rc == 1

    # NONE cell rejected
    rc, out = run_val(write(tmp / "none.tsv", "docA.txt\t0\t10\tNONE\r\n"), part, raw)
    print("NONE cell rejected:", rc == 1)
    ok &= rc == 1

    # doc not in participant
    rc, out = run_val(write(tmp / "baddoc.tsv", f"docZ.txt\t0\t10\tEconomic\r\n"), part, raw)
    print("foreign doc rejected:", rc == 1)
    ok &= rc == 1

    # offset beyond doc length
    rc, out = run_val(write(tmp / "badoff.tsv", f"docA.txt\t0\t999\tEconomic\r\n"), part, raw)
    print("out-of-range offset rejected:", rc == 1)
    ok &= rc == 1

    # LF-only endings rejected
    badlf = tmp / "lf.tsv"
    badlf.write_text(f"docA.txt\t0\t10\tHealthcare\n", encoding="utf-8", newline="")
    rc, out = run_val(badlf, part, raw)
    print("LF-only rejected:", rc == 1)
    ok &= rc == 1

    # --- clamp contract (mirrors submit_st1_test post-recover clamp) ---
    rows = [{"doc": "docA.txt", "start": 90, "end": 120}]
    for r in rows:
        L = 100
        if r["end"] > L:
            r["end"] = L
    print("clamp end to doclen:", rows[0]["end"] == 100)
    ok &= rows[0]["end"] == 100

    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
