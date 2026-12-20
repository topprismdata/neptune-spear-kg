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


if __name__ == "__main__":
    unittest.main()
