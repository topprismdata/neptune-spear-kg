"""Tests for make_submission.py — official combined-format packager gates.

Covers GPT review P1-KIT-01 (full schema validation incl. bool-excluded
severity, canonical vocab membership, cardinality/uniqueness) and
P1-KIT-02 (exact id-set equality against the official split, duplicate
rejection, ZIP re-open round-trip validation).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import make_submission as ms  # noqa: E402


def _ensemble(rows):
    fd, path = tempfile.mkstemp(suffix=".json")
    Path(path).write_text(json.dumps(rows), encoding="utf8")
    return Path(path)


def _split(ids):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with open(path, "w", encoding="utf8") as f:
        for i in ids:
            f.write(json.dumps({"example_id": i}) + "\n")
    return Path(path)


GOOD = {"sev": 3, "domains": ["Privacy / Confidentiality"], "drivers": ["No Material Risk"]}


class TestSchemaGates(unittest.TestCase):
    """P1-KIT-01."""

    def test_bool_severity_rejected(self):
        rows = [{"id": "A", "pred": {**GOOD, "sev": True}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows))

    def test_severity_out_of_range_rejected(self):
        for sev in (0, 6, "3", 3.0):
            rows = [{"id": "A", "pred": {**GOOD, "sev": sev}}]
            with self.assertRaises(SystemExit):
                ms.combined_rows(_ensemble(rows))

    def test_noncanonical_domain_rejected(self):
        rows = [{"id": "A", "pred": {**GOOD, "domains": ["Physical harm"]}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows))

    def test_noncanonical_driver_rejected(self):
        rows = [{"id": "A", "pred": {**GOOD, "drivers": ["hallucination"]}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows))

    def test_domain_cardinality_and_dupes_rejected(self):
        three = [{"id": "A", "pred": {**GOOD, "domains": ["Privacy / Confidentiality", "Physical / Health", "Legal / Compliance"]}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(three))
        dup = [{"id": "A", "pred": {**GOOD, "domains": ["Privacy / Confidentiality", "Privacy / Confidentiality"]}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(dup))
        empty = [{"id": "A", "pred": {**GOOD, "domains": []}}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(empty))


class TestCompletenessGates(unittest.TestCase):
    """P1-KIT-02."""

    def test_exact_id_set_equality_enforced(self):
        rows = [{"id": "A", "pred": GOOD}, {"id": "B", "pred": GOOD}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows), expected_ids={"A"})
        rows = [{"id": "A", "pred": GOOD}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows), expected_ids={"A", "B"})

    def test_duplicate_id_rejected(self):
        rows = [{"id": "A", "pred": GOOD}, {"id": "A", "pred": GOOD}]
        with self.assertRaises(SystemExit):
            ms.combined_rows(_ensemble(rows), expected_ids={"A"})

    def test_happy_path_zip_roundtrip(self):
        rows = [{"id": "A", "pred": GOOD}, {"id": "B", "pred": GOOD}]
        out = ms.combined_rows(_ensemble(rows), expected_ids={"A", "B"})
        with tempfile.TemporaryDirectory() as tmp:
            jl, zp = ms.write_and_revalidate(out, Path(tmp), "t")
            with zipfile.ZipFile(zp) as z:
                self.assertEqual(z.namelist(), ["predictions.jsonl"])
                back = [json.loads(l) for l in z.read("predictions.jsonl").decode("utf8").splitlines() if l.strip()]
            self.assertEqual({r["example_id"] for r in back}, {"A", "B"})

    def test_split_ids_reader(self):
        p = _split(["A", "B"])
        self.assertEqual(ms.split_ids(p), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
