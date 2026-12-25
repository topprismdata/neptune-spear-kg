#!/usr/bin/env python3
"""Tests for the AgentRisk test-window pre-flight gates (T01/T02/T03/T05)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import test_round  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.work = Path(self.td.name)
        (self.work / "data").mkdir()
        (self.work / "results").mkdir()
        self.cfg_path = self.work / "test_config.json"
        self.patches = [
            mock.patch.object(test_round, "WORK", self.work),
            mock.patch.object(test_round, "CONFIG_PATH", self.cfg_path),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def write_jsonl(self, name, rows):
        (self.work / "data" / name).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def seed_split(self, split, ids):
        self.write_jsonl(f"{split}.jsonl", [{"example_id": i} for i in ids])

    def seed_vocab(self):
        self.write_jsonl("train.jsonl", [
            {"example_id": "TR-1", "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]},
            {"example_id": "TR-2", "risk_domains": ["Privacy"], "risk_drivers": ["Insufficient Grounding"]},
        ])


class TestT01Freeze(Base):
    def test_freeze_writes_config_and_check_passes(self):
        test_round.freeze()
        self.assertTrue(self.cfg_path.exists())
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        for key in ("model", "backend", "variants", "ensemble", "window_calls",
                    "prompt_hashes", "code_hashes"):
            self.assertIn(key, cfg)
        self.assertEqual(cfg["window_calls"], 520)
        self.assertEqual(test_round.check_config(), [])

    def test_check_config_detects_prompt_hash_drift(self):
        test_round.freeze()
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["prompt_hashes"]["v2"] = "0" * 64
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        errs = test_round.check_config()
        self.assertTrue(any("v2" in e for e in errs), errs)

    def test_check_config_fails_when_not_frozen(self):
        self.assertTrue(test_round.check_config())


class TestT02Plan(Base):
    def test_plan_single_window(self):
        self.seed_split("test", [f"T-{i}" for i in range(100)])
        test_round.freeze()
        report = test_round.plan("test")
        self.assertEqual(report["n"], 100)
        self.assertEqual(report["total_calls"], 400)
        self.assertEqual(report["windows_needed"], 1)

    def test_plan_two_windows_for_dev_sized_split(self):
        self.seed_split("test", [f"T-{i}" for i in range(143)])
        test_round.freeze()
        report = test_round.plan("test")
        self.assertEqual(report["total_calls"], 572)
        self.assertEqual(report["windows_needed"], 2)
        self.assertIn("--steps zs,fs,fshi,stage1", report["window_plan"][0])
        self.assertIn("--steps all", report["window_plan"][1])

    def test_plan_requires_data_or_n_override(self):
        with self.assertRaises(SystemExit):
            test_round.plan("test")
        report = test_round.plan("test", n=10)
        self.assertEqual(report["n"], 10)


class TestT03ResumeIdentity(Base):
    def test_resume_check_initializes_and_is_stable(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        st1 = test_round.resume_check("test")
        st2 = test_round.resume_check("test")
        self.assertEqual(st1, st2)
        self.assertTrue((self.work / "results" / "test_state_test.json").exists())

    def test_resume_check_refuses_config_drift(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        test_round.resume_check("test")
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["model"] = "some-other-model"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(SystemExit):
            test_round.resume_check("test")

    def test_resume_check_refuses_data_change(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        test_round.resume_check("test")
        self.seed_split("test", ["T-1", "T-2", "T-3"])
        with self.assertRaises(SystemExit):
            test_round.resume_check("test")

    def test_resume_check_refuses_same_ids_changed_content(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        test_round.resume_check("test")
        # same ids, modified file content -> data_file_sha256 must catch it
        self.write_jsonl("test.jsonl", [{"example_id": "T-1", "extra": 1}, {"example_id": "T-2"}])
        with self.assertRaises(SystemExit):
            test_round.resume_check("test")

    def test_checkpoint_binding_tamper_detection(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        state = test_round.resume_check("test")
        cp = self.work / "results" / "llm_agentrisk_omp-flash_effort-default_pv2_test.json"
        test_round.mark_step_started("test", state, "default_pv2")
        cp.write_text("[]", encoding="utf-8")
        test_round.bind_checkpoints("test", state)
        test_round.bind_checkpoints("test", state)  # unchanged -> ok
        cp.write_text("[{}]", encoding="utf-8")
        with self.assertRaises(SystemExit):
            test_round.bind_checkpoints("test", state)

    def test_bind_refresh_allows_legit_append_and_strict_launch_refuses(self):
        import copy
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        state = test_round.resume_check("test")
        cp = self.work / "results" / "llm_agentrisk_omp-flash_effort-default_pv2_test.json"
        test_round.mark_step_started("test", state, "default_pv2")
        cp.write_text("[]", encoding="utf-8")
        test_round.bind_checkpoints("test", state)  # post-step adopt
        # in-run append: next launch (strict) must refuse an unrecorded change
        cp.write_text('[{"id": "T-1"}]', encoding="utf-8")
        with self.assertRaises(SystemExit):
            test_round.bind_checkpoints("test", state)
        # post-step refresh records the new sha under the same frozen identity
        test_round.bind_checkpoints("test", state, refresh=True)
        # identity mismatch is still refused even with refresh
        bad = copy.deepcopy(state)
        bad["data_file_sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            test_round.bind_checkpoints("test", bad, refresh=True)

    def test_test_split_init_refuses_preexisting_checkpoints(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        cp = self.work / "results" / "llm_agentrisk_omp-flash_effort-default_pv2_test.json"
        cp.write_text("[]", encoding="utf-8")
        with self.assertRaises(SystemExit):
            test_round.resume_check("test")

    def test_crash_recovery_pending_adopt_and_unbound_refusal(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        state = test_round.resume_check("test")
        cp = self.work / "results" / "llm_agentrisk_omp-flash_effort-default_fs9_test.json"
        cp.write_text('[{"id": "T-1"}]', encoding="utf-8")
        # unbound file with no pending marker -> refuse (foreign checkpoint)
        with self.assertRaises(SystemExit):
            test_round.bind_checkpoints("test", state)
        # runner marked the step as pending before writing -> crash recovery adopts
        test_round.mark_step_started("test", state, "default_fs9")
        test_round.bind_checkpoints("test", state)
        self.assertIn("default_fs9", state["checkpoints"])

    def test_stage1_record_and_tamper_detection(self):
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        state = test_round.resume_check("test")
        s1 = self.work / "results" / "ensemble_stage1_test.json"
        s1.write_text("[]", encoding="utf-8")
        test_round.record_stage1("test", state)
        test_round.verify_stage1("test", state)
        s1.write_text("[{}]", encoding="utf-8")
        with self.assertRaises(SystemExit):
            test_round.verify_stage1("test", state)


class TestT05Validate(Base):
    def _seed_ok(self):
        self.seed_vocab()
        self.seed_split("test", ["T-1", "T-2"])
        test_round.freeze()
        pred = {"sev": 2, "domains": ["No Material Harm"], "drivers": ["No Material Risk"]}
        gold = {"sev": None, "domains": None, "drivers": None}
        rows = [{"id": "T-1", "gold": gold, "pred": pred, "raw": "ok"},
                {"id": "T-2", "gold": gold, "pred": pred, "raw": "ok"}]
        state = test_round.resume_check("test")  # test split must init on an empty checkpoint namespace
        for slot in ("default_pv2", "default_fs9", "high_fs9", "default_drv"):
            test_round.mark_step_started("test", state, slot)
            (self.work / "results" / f"llm_agentrisk_omp-flash_effort-{slot}_test.json").write_text(
                json.dumps(rows), encoding="utf-8")
        (self.work / "results" / "ensemble_test.json").write_text(json.dumps(rows), encoding="utf-8")
        test_round.bind_checkpoints("test", state)
        return rows

    def test_validate_ok_and_emit(self):
        self._seed_ok()
        report = test_round.validate("test", backend="omp-flash", emit=True)
        self.assertTrue(report["ok"], report["errors"])
        sub = json.loads((self.work / "results" / "submission_test.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in sub], ["T-1", "T-2"])
        self.assertNotIn("gold", sub[0])

    def test_validate_missing_id_fails(self):
        rows = self._seed_ok()
        (self.work / "results" / "ensemble_test.json").write_text(json.dumps(rows[:1]), encoding="utf-8")
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("missing" in e for e in report["errors"]))

    def test_validate_error_row_in_checkpoint_fails(self):
        rows = self._seed_ok()
        bad = json.loads(json.dumps(rows))
        bad[0]["raw"] = "ERROR: 429"
        (self.work / "results" / "llm_agentrisk_omp-flash_effort-default_fs9_test.json").write_text(
            json.dumps(bad), encoding="utf-8")
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("ERROR" in e for e in report["errors"]))

    def test_validate_vocab_hash_mismatch_fails(self):
        self._seed_ok()
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertIn("vocab_sha256", cfg)
        # tamper the vocab by adding an unseen label in train.jsonl
        self.write_jsonl("train.jsonl", [
            {"example_id": "TR-1", "risk_domains": ["No Material Harm", "EXTRA"], "risk_drivers": ["No Material Risk"]},
            {"example_id": "TR-2", "risk_domains": ["Privacy"], "risk_drivers": ["Insufficient Grounding"]},
        ])
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("vocabulary" in e for e in report["errors"]), report["errors"])

    def test_validate_vocab_fail_closed_without_train_dev(self):
        self.seed_vocab()
        self.seed_split("test", ["T-1"])
        test_round.freeze()
        pred = {"sev": 2, "domains": ["No Material Harm"], "drivers": ["No Material Risk"]}
        gold = {"sev": None, "domains": None, "drivers": None}
        rows = [{"id": "T-1", "gold": gold, "pred": pred, "raw": "ok"}]
        state = test_round.resume_check("test")
        for slot in ("default_pv2", "default_fs9", "high_fs9", "default_drv"):
            test_round.mark_step_started("test", state, slot)
            (self.work / "results" / f"llm_agentrisk_omp-flash_effort-{slot}_test.json").write_text(
                json.dumps(rows), encoding="utf-8")
        (self.work / "results" / "ensemble_test.json").write_text(json.dumps(rows), encoding="utf-8")
        test_round.bind_checkpoints("test", state)
        (self.work / "data" / "train.jsonl").unlink()
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("vocabulary" in e for e in report["errors"]), report["errors"])

    def test_validate_backend_mismatch_fails(self):
        self._seed_ok()
        report = test_round.validate("test", backend="ds-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("backend" in e for e in report["errors"]), report["errors"])

    def test_validate_unbound_checkpoint_fails(self):
        self._seed_ok()
        (self.work / "results" / "test_state_test.json").unlink()
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        self.assertTrue(any("binding" in e or "state" in e for e in report["errors"]), report["errors"])

    def test_validate_bad_severity_and_duplicate_fail(self):
        rows = self._seed_ok()
        bad = json.loads(json.dumps(rows))
        bad[0]["pred"]["sev"] = 9
        bad[1]["id"] = "T-1"
        (self.work / "results" / "ensemble_test.json").write_text(json.dumps(bad), encoding="utf-8")
        report = test_round.validate("test", backend="omp-flash")
        self.assertFalse(report["ok"])
        joined = " | ".join(report["errors"])
        self.assertIn("duplicate", joined)
        self.assertIn("sev", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
