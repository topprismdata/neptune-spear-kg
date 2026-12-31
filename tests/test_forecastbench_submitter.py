#!/usr/bin/env python3
"""Contract test for the ForecastBench submitter's strict schema validator.

Validates the LAST generated official submission artifact against its round question
set using the submitter's own validate_submission() — the exact gate that guards every
upload. Offline, deterministic, no network.

Run: ~/.pyenv/versions/3.10.14/bin/python3 -m unittest tests/test_forecastbench_submitter.py -v
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FB_DIR = os.path.join(ROOT, "benchmarks", "forecastbench")
sys.path.insert(0, FB_DIR)

import submit_forecastbench_v44 as submitter  # noqa: E402

ROUND = "2026-12-06"
QS_PATH = os.path.join(FB_DIR, "raw", f"questions_{ROUND}.json")
SUB_PATH = os.path.join(FB_DIR, "submissions", f"{ROUND}.ONSO-Research.ONSO-v4.4-Stat.json")


@unittest.skipUnless(os.path.isfile(SUB_PATH), f"submission artifact missing: {SUB_PATH}")
class TestForecastBenchSubmitter(unittest.TestCase):
    @staticmethod
    def _load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def test_last_submission_passes_official_validator(self):
        q_doc = self._load(QS_PATH)
        sub_doc = self._load(SUB_PATH)
        n = submitter.validate_submission(q_doc, sub_doc)
        self.assertGreater(n, 0)
        self.assertEqual(sub_doc["question_set"], f"{ROUND}-llm.json")

    def test_validator_rejects_out_of_bounds_probability(self):
        q_doc = self._load(QS_PATH)
        sub_doc = self._load(SUB_PATH)
        sub_doc["forecasts"][0]["forecast"] = 1.5  # out of [0.01, 0.99]
        with self.assertRaises(AssertionError):
            submitter.validate_submission(q_doc, sub_doc)

    def test_validator_rejects_missing_forecast(self):
        q_doc = self._load(QS_PATH)
        sub_doc = self._load(SUB_PATH)
        sub_doc["forecasts"] = sub_doc["forecasts"][1:]  # drop one required forecast
        with self.assertRaises(AssertionError):
            submitter.validate_submission(q_doc, sub_doc)


class TestForecastBenchNaming(unittest.TestCase):
    """Official wiki §4.1/§6.1 file naming + §4.2 five-key schema."""

    def test_non_anonymous_filename(self):
        self.assertEqual(
            submitter.submission_filename("2027-01-03", "ONSO-Research", 1),
            "2027-01-03.ONSO-Research.1.json",
        )

    def test_anonymous_filename(self):
        self.assertEqual(
            submitter.submission_filename("2027-01-03", "ONSO-Research", 2, anonymous_number=17),
            "2027-01-03.anonymous-17.2.json",
        )

    def test_generate_stat_uses_official_name_and_five_keys(self):
        import tempfile
        from pathlib import Path
        orig_dir = submitter.SUBMISSIONS_DIR
        try:
            with tempfile.TemporaryDirectory() as td:
                submitter.SUBMISSIONS_DIR = Path(td)
                out = submitter.generate_submission(ROUND, mode="stat")
                self.assertEqual(out.name, f"{ROUND}.ONSO-Research.1.json")
                doc = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(
                    sorted(doc.keys()),
                    ["forecasts", "model", "model_organization", "organization", "question_set"],
                )
        finally:
            submitter.SUBMISSIONS_DIR = orig_dir

    def test_generate_anonymous_fields(self):
        import tempfile
        from pathlib import Path
        orig_dir = submitter.SUBMISSIONS_DIR
        try:
            with tempfile.TemporaryDirectory() as td:
                submitter.SUBMISSIONS_DIR = Path(td)
                out = submitter.generate_submission(ROUND, mode="stat", set_number=2, anonymous_number=17)
                self.assertEqual(out.name, f"{ROUND}.anonymous-17.2.json")
                doc = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(doc["organization"], "Anonymous 17")
                self.assertEqual(doc["model_organization"], "Anonymous 17")
        finally:
            submitter.SUBMISSIONS_DIR = orig_dir


if __name__ == "__main__":
    unittest.main()
