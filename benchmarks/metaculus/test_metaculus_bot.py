#!/usr/bin/env python3
"""Behavior-driven unit tests for ONSO v4.3 Metaculus Bot."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metaculus_client import MetaculusClient
from onso_metaculus_bot import extract_json_object, forecast_post, format_admiralty_comment


class TestOnsoMetaculusBot(unittest.TestCase):
    def test_binary_payload_clamps_extremes(self):
        self.assertEqual(
            MetaculusClient.build_binary_payload(12345, 1.5),
            [{"question": 12345, "probability_yes": 0.99}],
        )
        self.assertEqual(
            MetaculusClient.build_binary_payload("999", -0.2),
            [{"question": 999, "probability_yes": 0.01}],
        )
        self.assertEqual(
            MetaculusClient.build_binary_payload(42, 0.37126),
            [{"question": 42, "probability_yes": 0.3713}],
        )

    def test_extract_json_handles_think_tags_and_fences(self):
        raw = (
            "<think>Let me weigh the evidence carefully.</think>\n"
            "```json\n"
            '{"base_rate_prior": 0.15, "prior_rationale": "short horizon", "evidence": []}\n'
            "```"
        )
        parsed = extract_json_object(raw)
        self.assertAlmostEqual(parsed["base_rate_prior"], 0.15)
        self.assertEqual(parsed["evidence"], [])

    def test_forecast_post_popperian_falsification_lowers_posterior(self):
        fake_post = {
            "id": 46932,
            "title": "Will Tesla deliver a production Cybercab before Jan 1, 2027?",
            "question": {
                "id": 47186,
                "type": "binary",
                "scheduled_close_time": "2026-12-29T00:00:00Z",
                "resolution_criteria": "Resolves Yes if external retail customer receives production Cybercab.",
            },
        }

        def fake_llm(title, criteria, close_time, news):
            return {
                "model": "DeepSeek-Flash",
                "base_rate_prior": 0.20,
                "prior_rationale": "Only 14 days left in 2026.",
                "evidence": [
                    {
                        "direction": "contradicts",
                        "admiralty": "A1",
                        "diagnosticity": 0.90,
                        "summary": "Official Q3 earnings call guided volume production to 2027.",
                    }
                ],
            }

        res = forecast_post(fake_post, llm_fn=fake_llm, news_fn=lambda q: ["[Dec 16] News headline"])
        self.assertEqual(res["question_id"], 47186)
        self.assertLess(res["posterior_p"], res["prior_p"])
        self.assertLess(res["delta_db"], 0.0)
        comment = format_admiralty_comment(res)
        self.assertIn("ONSO v4.3", comment)
        self.assertIn("A1", comment)


if __name__ == "__main__":
    unittest.main()
