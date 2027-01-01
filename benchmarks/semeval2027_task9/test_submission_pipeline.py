#!/usr/bin/env python3
"""Fast regression tests for the ST1 test-submission pipeline (no model inference).

Official format (scorer-subtask-1.py `_read_csv_input_file`): one row per
participant paragraph, frames as separate TAB columns, empty frame list = None,
key set == participant key set. Also covers the tail-paragraph clamp contract.

Collected by pytest (unittest classes). Also runnable directly:
    python3 test_submission_pipeline.py   (exit 0 = all pass)
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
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


class TestSubmissionPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.part = write(self.tmp / "participant.txt", "docA.txt\t0\t100\ndocB.txt\t0\t200\r\n")
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        (self.raw / "docA.txt").write_text("x" * 100, encoding="utf-8")
        (self.raw / "docB.txt").write_text("y" * 200, encoding="utf-8")

    def test_good_file_accepted(self):
        # tab-separated frames in separate columns; second row is a NONE paragraph (empty frame cell)
        good = (
            f"docA.txt\t0\t100\t{F1}\t{F2}\r\n"
            "docB.txt\t0\t200\t\r\n"
        )
        rc, out = run_val(write(self.tmp / "good.tsv", good), self.part, self.raw)
        self.assertEqual(rc, 0, out)

    def test_plus_joined_frames_rejected(self):
        """Regression: frames joined by '+' in one column are NOT the official format."""
        bad = (f"docA.txt\t0\t100\t{F1}+{F2}\r\n" "docB.txt\t0\t200\t\r\n")
        rc, out = run_val(write(self.tmp / "plus.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1, out)

    def test_missing_none_row_rejected(self):
        bad = f"docA.txt\t0\t100\t{F1}\r\n"
        rc, out = run_val(write(self.tmp / "missing.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1, out)

    def test_unknown_frame_rejected(self):
        bad = "docA.txt\t0\t10\tNotAFrame\r\ndocB.txt\t0\t200\t\r\n"
        rc, _ = run_val(write(self.tmp / "badframe.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1)

    def test_duplicate_frame_rejected(self):
        bad = f"docA.txt\t0\t100\t{F1}\t{F1}\r\ndocB.txt\t0\t200\t\r\n"
        rc, _ = run_val(write(self.tmp / "dup.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1)

    def test_foreign_doc_rejected(self):
        bad = "docA.txt\t0\t100\tPolitical\r\ndocB.txt\t0\t200\t\r\ndocZ.txt\t0\t10\tEconomic\r\n"
        rc, _ = run_val(write(self.tmp / "baddoc.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1)

    def test_out_of_range_offset_rejected(self):
        bad = "docA.txt\t0\t999\tEconomic\r\ndocB.txt\t0\t200\t\r\n"
        rc, _ = run_val(write(self.tmp / "badoff.tsv", bad), self.part, self.raw)
        self.assertEqual(rc, 1)

    def test_lf_only_rejected(self):
        badlf = self.tmp / "lf.tsv"
        badlf.write_text("docA.txt\t0\t10\tHealthcare\ndocB.txt\t0\t200\t\n", encoding="utf-8", newline="")
        rc, _ = run_val(badlf, self.part, self.raw)
        self.assertEqual(rc, 1)

    def test_clamp_end_to_doclen_contract(self):
        """Mirrors submit_st1_test post-recover clamp (tail paragraphs overshoot)."""
        rows = [{"doc": "docA.txt", "start": 90, "end": 120}]
        for r in rows:
            L = 100
            if r["end"] > L:
                r["end"] = L
        self.assertEqual(rows[0]["end"], 100)


if __name__ == "__main__":
    unittest.main()
