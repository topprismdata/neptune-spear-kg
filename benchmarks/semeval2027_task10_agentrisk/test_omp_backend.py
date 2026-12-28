#!/usr/bin/env python3
"""Unit tests for the omp CLI backend used by run_dev_via_omp.py (no network)."""
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dev_via_omp import FAKE_ENV, flatten_messages, omp_llm  # noqa: E402


class TestFlatten(unittest.TestCase):
    def test_zero_shot_shape(self):
        msgs = [{"role": "system", "content": "SYS"},
                {"role": "user", "content": "U1"}]
        t = flatten_messages(msgs)
        self.assertIn("SYSTEM INSTRUCTIONS:\nSYS", t)
        self.assertIn("USER:\nU1", t)
        self.assertNotIn("EXAMPLE", t)
        self.assertTrue(t.endswith("ASSISTANT (return only the JSON object):"))

    def test_fewshot_pairing(self):
        msgs = [{"role": "system", "content": "SYS"},
                {"role": "user", "content": "E1"}, {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q"}]
        t = flatten_messages(msgs)
        self.assertIn("EXAMPLE USER:\nE1", t)
        self.assertIn("EXAMPLE ASSISTANT:\nA1", t)
        self.assertIn("USER:\nQ", t)
        self.assertLess(t.index("EXAMPLE USER:"), t.index("USER:\nQ"))


@unittest.skipUnless(shutil.which("omp"), "omp CLI not on PATH (CI runners have no omp)")
class TestOmpLlmSmoke(unittest.TestCase):
    def test_returns_text_for_trivial_prompt(self):
        try:
            reply = omp_llm([{"role": "system", "content": "Reply with exactly: OK"},
                             {"role": "user", "content": "ping"}], effort=None, timeout=120)
        except RuntimeError as e:
            self.skipTest(f"omp backend unavailable: {e}")
        self.assertTrue(reply.strip())
        self.assertIn("OK", reply)


if __name__ == "__main__":
    unittest.main(verbosity=2)
