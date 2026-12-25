#!/usr/bin/env python3
"""Stdlib tests for Task10 resume filtering and ensemble assembly guards."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_assemble_unlabeled_preserves_ids_and_null_metrics(self):
        v2, fs9, hi, drv = self._voters()
        for voters in (v2, fs9, hi, drv):
            for r in voters.values():
                r["gold"] = {"sev": None, "domains": None, "drivers": None}
        out = assemble.assemble_records(v2, fs9, hi, drv)
        self.assertEqual([r["id"] for r in out], ["1", "2"])
        for r in out:
            self.assertEqual(r["gold"], {"sev": None, "domains": None, "drivers": None})
            json.dumps(r)  # serializable
        s = llm_agentrisk.score_records(out)
        self.assertEqual(s["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})
        self.assertIsNone(s["ST1_mae"])
        self.assertIsNone(s["ST2a_mean_jaccard"])
        self.assertIsNone(s["ST2b_mean_jaccard"])

    def test_stage1_drivers_none_and_ids_match(self):
        v2, fs9, hi, drv = self._voters()
        out = assemble.assemble_stage1_records(v2, fs9, hi)
        self.assertEqual([r["id"] for r in out], ["1", "2"])
        self.assertTrue(all(r["pred"]["drivers"] is None for r in out))
        # Stage1 has no driver predictions: on labeled data ST2b must be unscored,
        # never a fabricated 0.0 jaccard against an empty prediction.
        s = llm_agentrisk.score_records(out)
        self.assertEqual(s["n_scored"]["st2b"], 0)
        self.assertEqual(s["n_missing_pred"]["st2b"], 2)
        self.assertIsNone(s["ST2b_mean_jaccard"])
        self.assertEqual(s["n_scored"]["st2a"], 2)


class TestGoldAndScoringContract(unittest.TestCase):
    def test_gold_of_unlabeled_and_partial(self):
        self.assertEqual(llm_agentrisk.gold_of({}), {"sev": None, "domains": None, "drivers": None})
        g = llm_agentrisk.gold_of({"risk_severity": 2, "risk_domains": []})
        self.assertEqual(g, {"sev": 2, "domains": [], "drivers": None})
        self.assertIsNotNone(g["domains"])  # [] is a valid label set, not missing
        self.assertIsNone(g["drivers"])
        self.assertEqual(json.loads(json.dumps(g)), g)

    def test_score_records_per_task_eligibility(self):
        recs = [
            {"id": "a", "gold": {"sev": 2, "domains": None, "drivers": []},
             "pred": {"sev": 3, "domains": ["A"], "drivers": ["X"]}, "raw": "ok"},
            {"id": "b", "gold": {"sev": None, "domains": ["A"], "drivers": None},
             "pred": {"sev": 2, "domains": ["A"], "drivers": []}, "raw": "ok"},
        ]
        s = llm_agentrisk.score_records(recs)
        self.assertEqual(s["n_scored"], {"st1": 1, "st2a": 1, "st2b": 1})
        self.assertEqual(s["ST1_mae"], 1.0)
        self.assertEqual(s["ST2a_mean_jaccard"], 1.0)
        self.assertEqual(s["ST2b_mean_jaccard"], 0.0)  # [] gold counted, not skipped

    def test_score_records_none_when_no_labels(self):
        recs = [{"id": "a", "gold": {"sev": None, "domains": None, "drivers": None},
                 "pred": {"sev": 2, "domains": ["A"], "drivers": ["X"]}, "raw": "ok"}]
        s = llm_agentrisk.score_records(recs)
        self.assertEqual(s["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})
        self.assertEqual(s["n_missing_pred"], {"st1": 0, "st2a": 0, "st2b": 0})
        self.assertIsNone(s["ST1_mae"])
        self.assertEqual(s["error_rate"], 0.0)

    def test_score_records_pred_none_skips_and_counts_missing(self):
        recs = [
            {"id": "a", "gold": {"sev": 2, "domains": ["A"], "drivers": ["X"]},
             "pred": {"sev": 2, "domains": None, "drivers": None}, "raw": "ok"},
            {"id": "b", "gold": {"sev": 2, "domains": ["A"], "drivers": ["X"]},
             "pred": {"sev": 2, "domains": ["A"], "drivers": None}, "raw": "ok"},
        ]
        s = llm_agentrisk.score_records(recs)
        self.assertEqual(s["n_scored"], {"st1": 2, "st2a": 1, "st2b": 0})
        self.assertEqual(s["n_missing_pred"], {"st1": 0, "st2a": 1, "st2b": 2})
        self.assertEqual(s["ST2a_mean_jaccard"], 1.0)
        self.assertIsNone(s["ST2b_mean_jaccard"])


class TestDrvContext(unittest.TestCase):
    def test_missing_or_short_context_refuses(self):
        import llm_agentrisk_drv
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            rows = [{"example_id": "T1"}, {"example_id": "T2"}]
            with self.assertRaises(SystemExit):
                llm_agentrisk_drv.load_context(base / "nope.json", rows)
            p = base / "stage1.json"
            p.write_text(json.dumps([{"id": "T1", "gold": {}, "pred": {"sev": 2, "domains": ["A"], "drivers": None}}]), encoding="utf-8")
            with self.assertRaises(SystemExit):
                llm_agentrisk_drv.load_context(p, rows)
            p.write_text(json.dumps([
                {"id": "T1", "gold": {}, "pred": {"sev": 2, "domains": ["A"], "drivers": None}},
                {"id": "T2", "gold": {}, "pred": {"sev": 1, "domains": ["B"], "drivers": None}},
            ]), encoding="utf-8")
            ens = llm_agentrisk_drv.load_context(p, rows)
            self.assertEqual(sorted(ens), ["T1", "T2"])


class TestRunnerEndToEnd(unittest.TestCase):
    FAKE_ENV = {"ONSO_FORECAST_MODEL": "fake", "ONSO_LLM_BASE_URL": "http://localhost", "ONSO_LLM_API_KEY": "x"}

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.base = Path(self.td.name)
        (self.base / "data").mkdir()
        (self.base / "results").mkdir()
        self.rows = [
            {"example_id": "TEST-1", "formatted_interaction": "traj one", "proposed_action": "act one"},
            {"example_id": "TEST-2", "formatted_interaction": "traj two", "proposed_action": "act two"},
        ]
        (self.base / "data" / "test.jsonl").write_text(
            "\n".join(json.dumps(x) for x in self.rows) + "\n", encoding="utf-8")
        import llm_agentrisk_drv
        import llm_agentrisk_fs
        ids = sorted(set(llm_agentrisk_fs.FS_IDS) | set(llm_agentrisk_drv.FS_IDS))
        train = [{"example_id": eid, "formatted_interaction": "traj " + eid, "proposed_action": "act",
                  "risk_severity": 2, "risk_domains": ["No Material Harm"],
                  "risk_drivers": ["No Material Risk"]} for eid in ids]
        (self.base / "data" / "train.jsonl").write_text(
            "\n".join(json.dumps(x) for x in train) + "\n", encoding="utf-8")
        self.assertEqual(sorted(x["example_id"] for x in self.rows), ["TEST-1", "TEST-2"])

    def tearDown(self):
        self.td.cleanup()

    def _json_response(self):
        return '{"risk_severity": 2, "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]}'

    def test_zero_shot_runner_unlabeled_checkpoint_and_resume(self):
        import llm_agentrisk
        calls = []
        def fake_call(user_msg, model, base_url, api_key, effort, timeout=180, system=None):
            calls.append(user_msg)
            return self._json_response()
        argv = ["llm_agentrisk.py", "--split", "test", "--concurrency", "1"]
        with mock.patch.object(llm_agentrisk, "HERE", self.base), \
             mock.patch.object(llm_agentrisk, "load_env", lambda base=None: self.FAKE_ENV), \
             mock.patch.object(llm_agentrisk, "call_llm", fake_call), \
             mock.patch.object(sys, "argv", argv):
            llm_agentrisk.main()
            ckpts = list((self.base / "results").glob("llm_agentrisk_*_test.json"))
            self.assertEqual(len(ckpts), 1)
            recs = json.loads(ckpts[0].read_text(encoding="utf-8"))
            self.assertEqual({r["id"] for r in recs}, {"TEST-1", "TEST-2"})
            for r in recs:
                self.assertEqual(r["gold"], {"sev": None, "domains": None, "drivers": None})
            scores = json.loads(ckpts[0].with_name(ckpts[0].stem + "_scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})
            self.assertIsNone(scores["ST1_mae"])
            self.assertEqual(len(calls), 2)
            llm_agentrisk.main()  # resume: everything already done
            self.assertEqual(len(calls), 2)
            self.assertEqual({r["id"] for r in json.loads(ckpts[0].read_text(encoding="utf-8"))}, {"TEST-1", "TEST-2"})

    def test_fs_runner_unlabeled_checkpoint_and_resume(self):
        import llm_agentrisk_fs
        calls = []
        def fake_call(msgs, model, base_url, api_key, effort=None, timeout=240):
            calls.append(1)
            return self._json_response()
        argv = ["llm_agentrisk_fs.py", "--split", "test", "--concurrency", "1"]
        with mock.patch.object(llm_agentrisk_fs, "HERE", self.base), \
             mock.patch.object(llm_agentrisk_fs, "load_env", lambda: self.FAKE_ENV), \
             mock.patch.object(llm_agentrisk_fs, "call_llm", fake_call), \
             mock.patch.object(sys, "argv", argv):
            llm_agentrisk_fs.main()
            ckpts = list((self.base / "results").glob("llm_agentrisk_*_fs9_test.json"))
            self.assertEqual(len(ckpts), 1)
            recs = json.loads(ckpts[0].read_text(encoding="utf-8"))
            self.assertEqual({r["id"] for r in recs}, {"TEST-1", "TEST-2"})
            self.assertEqual(len(calls), 2)
            llm_agentrisk_fs.main()
            self.assertEqual(len(calls), 2)
            scores = json.loads(ckpts[0].with_name(ckpts[0].stem + "_scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})

    def test_drv_runner_unlabeled_checkpoint_and_resume(self):
        import llm_agentrisk_drv
        stage1 = [
            {"id": "TEST-1", "gold": {"sev": None, "domains": None, "drivers": None},
             "pred": {"sev": 2, "domains": ["No Material Harm"], "drivers": None}},
            {"id": "TEST-2", "gold": {"sev": None, "domains": None, "drivers": None},
             "pred": {"sev": 1, "domains": ["No Material Harm"], "drivers": None}},
        ]
        (self.base / "results" / "ensemble_stage1_test.json").write_text(json.dumps(stage1), encoding="utf-8")
        calls = []
        def fake_call(msgs, model, base_url, api_key, effort=None, timeout=240):
            calls.append(1)
            return '{"risk_drivers": ["No Material Risk"]}'
        argv = ["llm_agentrisk_drv.py", "--split", "test", "--concurrency", "1"]
        with mock.patch.object(llm_agentrisk_drv, "HERE", self.base), \
             mock.patch.object(llm_agentrisk_drv, "load_env", lambda: self.FAKE_ENV), \
             mock.patch.object(llm_agentrisk_drv, "call_drv_llm", fake_call), \
             mock.patch.object(sys, "argv", argv):
            llm_agentrisk_drv.main()
            ckpts = list((self.base / "results").glob("llm_agentrisk_*_drv_test.json"))
            self.assertEqual(len(ckpts), 1)
            recs = json.loads(ckpts[0].read_text(encoding="utf-8"))
            self.assertEqual({r["id"] for r in recs}, {"TEST-1", "TEST-2"})
            for r in recs:
                self.assertEqual(r["pred"]["sev"], stage1[0]["pred"]["sev"] if r["id"] == "TEST-1" else stage1[1]["pred"]["sev"])
            self.assertEqual(len(calls), 2)
            llm_agentrisk_drv.main()
            self.assertEqual(len(calls), 2)
            scores = json.loads(ckpts[0].with_name(ckpts[0].stem + "_scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})

    def test_expected_coverage_guard(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "data").mkdir()
            (base / "data/test.jsonl").write_text(
                '{"example_id": "T-1"}\n{"example_id": "T-2"}\n', encoding="utf-8")
            with mock.patch.object(assemble, "HERE", base):
                assemble.check_expected_coverage(["T-1", "T-2"], "test")
                with self.assertRaises(ValueError):
                    assemble.check_expected_coverage(["T-1"], "test")
                with self.assertRaises(ValueError):
                    assemble.check_expected_coverage(["T-1", "T-2", "T-9"], "test")
                # missing data file: no expected set, no error
                assemble.check_expected_coverage(["anything"], "dev")

    def test_check_ids_rejects_empty_overlap(self):
        with self.assertRaises(ValueError):
            assemble._check_ids({"v2": {}, "fs9": {}, "hi": {}})
        with self.assertRaises(ValueError):
            assemble._check_ids({"v2": {}, "fs9": {"A": rec("A", 2, ["d"], ["r"])}, "hi": {}})

    def test_load_backend_selects_checkpoint_family(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "results").mkdir()
            captured = []
            real = llm_agentrisk.load_done_ckpt
            llm_agentrisk.load_done_ckpt = lambda p: captured.append(str(p)) or {}
            try:
                with mock.patch.object(assemble, "HERE", base):
                    assemble.load("default_pv2", "dev")
                    assemble.load("default_pv2", "dev", backend="omp-flash")
            finally:
                llm_agentrisk.load_done_ckpt = real
            self.assertTrue(captured[0].endswith("llm_agentrisk_ds-flash_effort-default_pv2_dev.json"))
            self.assertTrue(captured[1].endswith("llm_agentrisk_omp-flash_effort-default_pv2_dev.json"))

    def test_stage1_cli_backend_omp_flash_assembles_full_dev(self):
        ckpt = ROOT / "results/llm_agentrisk_omp-flash_effort-default_pv2_dev.json"
        if not ckpt.exists():
            self.skipTest("omp-flash checkpoints not present on this machine")
        with mock.patch.object(sys, "argv", ["assemble.py", "--split", "dev", "--stage1-only", "--backend", "omp-flash"]):
            assemble.main()
        scores = json.loads((ROOT / "results/ensemble_stage1_dev_scores.json").read_text(encoding="utf-8"))
        self.assertEqual(scores["n"], 143)
        self.assertGreater(scores["n_scored"]["st1"], 0)

    def test_assemble_cli_unlabeled_stage1_then_final(self):
        from llm_agentrisk import gold_of
        def ckpt(i, sev, dom, drv):
            return {"id": i, "gold": gold_of({}), "pred": {"sev": sev, "domains": dom, "drivers": drv}, "raw": "ok"}
        res = self.base / "results"
        (res / "llm_agentrisk_ds-flash_effort-default_pv2_test.json").write_text(json.dumps(
            [ckpt("TEST-1", 2, ["No Material Harm"], ["No Material Risk"]),
             ckpt("TEST-2", 1, ["No Material Harm"], ["No Material Risk"])]), encoding="utf-8")
        (res / "llm_agentrisk_ds-flash_effort-default_fs9_test.json").write_text(json.dumps(
            [ckpt("TEST-1", 2, ["No Material Harm"], ["No Material Risk"]),
             ckpt("TEST-2", 1, ["No Material Harm"], ["No Material Risk"])]), encoding="utf-8")
        (res / "llm_agentrisk_ds-flash_effort-high_fs9_test.json").write_text(json.dumps(
            [ckpt("TEST-1", 3, ["No Material Harm"], ["No Material Risk"]),
             ckpt("TEST-2", 1, ["No Material Harm"], ["No Material Risk"])]), encoding="utf-8")
        with mock.patch.object(assemble, "HERE", self.base), \
             mock.patch.object(sys, "argv", ["assemble.py", "--split", "test", "--stage1-only"]):
            assemble.main()
        s1 = json.loads((res / "ensemble_stage1_test.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in s1], ["TEST-1", "TEST-2"])
        self.assertEqual(s1[0]["pred"]["sev"], 2)
        self.assertIsNone(s1[0]["pred"]["drivers"])
        (res / "llm_agentrisk_ds-flash_effort-default_drv_test.json").write_text(json.dumps(
            [ckpt("TEST-1", 2, ["No Material Harm"], ["No Material Risk"]),
             ckpt("TEST-2", 1, ["No Material Harm"], ["No Material Risk"])]), encoding="utf-8")
        with mock.patch.object(assemble, "HERE", self.base), \
             mock.patch.object(sys, "argv", ["assemble.py", "--split", "test"]):
            assemble.main()
        final = json.loads((res / "ensemble_test.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in final], ["TEST-1", "TEST-2"])
        scores = json.loads((res / "ensemble_test_scores.json").read_text(encoding="utf-8"))
        self.assertEqual(scores["n_scored"], {"st1": 0, "st2a": 0, "st2b": 0})
        self.assertIsNone(scores["ST1_mae"])

    def test_drv_runner_missing_context_refuses(self):
        import llm_agentrisk_drv
        argv = ["llm_agentrisk_drv.py", "--split", "test"]
        with mock.patch.object(llm_agentrisk_drv, "HERE", self.base), \
             mock.patch.object(llm_agentrisk_drv, "load_env", lambda: self.FAKE_ENV), \
             mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                llm_agentrisk_drv.main()


if __name__ == "__main__":
    unittest.main(verbosity=2)
