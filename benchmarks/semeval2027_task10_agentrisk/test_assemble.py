#!/usr/bin/env python3
"""Stdlib tests for Task10 resume filtering and ensemble assembly guards."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import assemble  # noqa: E402
import llm_agentrisk  # noqa: E402


def rec(i, sev, dom, drv):
    return {
        "id": i,
        "gold": {"sev": 2, "domains": ["A"], "drivers": ["X"]},
        "pred": {"sev": sev, "domains": list(dom), "drivers": list(drv)},
        "raw": "ok",
    }


class TestTask10Resume(unittest.TestCase):
    def test_load_done_ckpt_filters_error_and_invalid_severity(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.json"
            rows = [
                rec("1", 2, ["A"], ["X"]),
                {"id": "2", "gold": {"sev": 2}, "pred": {"sev": None, "domains": [], "drivers": []}, "raw": "ERROR: 402"},
                {"id": "3", "gold": {"sev": 2}, "pred": {"sev": 9, "domains": [], "drivers": []}, "raw": "ok"},
                {"id": "4", "gold": {"sev": 2}, "pred": {"sev": 3, "domains": ["B"], "drivers": ["Y"]}, "raw": "ok"},
            ]
            p.write_text(json.dumps(rows), encoding="utf-8")
            done = llm_agentrisk.load_done_ckpt(p)
            self.assertEqual(sorted(done), ["1", "4"])
            rows_to_run = [{"example_id": r["id"]} for r in rows]
            todo = [r["example_id"] for r in rows_to_run if r["example_id"] not in done]
            self.assertEqual(todo, ["2", "3"])

    def test_load_done_ckpt_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.json"
            p.write_text(json.dumps([rec("1", 2, ["A"], ["X"]), rec("1", 3, ["A"], ["X"])]), encoding="utf-8")
            with self.assertRaises(ValueError):
                llm_agentrisk.load_done_ckpt(p)

    def test_task10_runners_share_filtered_loader(self):
        import llm_agentrisk_drv
        import llm_agentrisk_fs
        self.assertIs(llm_agentrisk_fs.load_done_ckpt, llm_agentrisk.load_done_ckpt)
        self.assertIs(llm_agentrisk_drv.load_done_ckpt, llm_agentrisk.load_done_ckpt)


class TestAssembleRecords(unittest.TestCase):
    def _voters(self):
        v2 = {"1": rec("1", 2, ["A"], ["X"]), "2": rec("2", 3, ["B"], ["Y"])}
        fs9 = {"1": rec("1", 2, ["A"], ["X"]), "2": rec("2", 3, ["B"], ["Y"])}
        hi = {"1": rec("1", 4, ["A", "B"], ["X", "Y"]), "2": rec("2", 3, ["B"], ["Y"])}
        drv = {"1": rec("1", 2, [], ["X"]), "2": rec("2", 3, [], ["Y"])}
        return v2, fs9, hi, drv

    def test_assemble_median_and_votes(self):
        out = {r["id"]: r for r in assemble.assemble_records(*self._voters())}
        self.assertEqual(out["1"]["pred"]["sev"], 2)
        self.assertEqual(out["1"]["pred"]["domains"], ["A"])
        self.assertEqual(out["1"]["pred"]["drivers"], ["X"])
        self.assertEqual(out["2"]["pred"]["sev"], 3)

    def test_assemble_rejects_missing_severity(self):
        v2, fs9, hi, drv = self._voters()
        hi["2"]["pred"]["sev"] = None
        with self.assertRaises(ValueError):
            assemble.assemble_records(v2, fs9, hi, drv)

    def test_assemble_rejects_id_set_mismatch(self):
        v2, fs9, hi, drv = self._voters()
        drv["3"] = rec("3", 2, ["A"], ["X"])
        with self.assertRaises(ValueError):
            assemble.assemble_records(v2, fs9, hi, drv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
