#!/usr/bin/env python3
"""Tests for Task9 fixes: language loader, model/eval contract, best-checkpoint saving,
LLM resume ERROR filtering. Stdlib-only except optional runner-import checks."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ct9_data  # noqa: E402
import llm_ckpt  # noqa: E402
import train_utils  # noqa: E402


class TestLangLoader(unittest.TestCase):
    def test_load_lang_annotations_filters_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "data/full-data/6_training-final-training-data/BG"
            d.mkdir(parents=True)
            (d / "subtask-1-annotations-with-paragraphs.txt").write_text(
                "BG_TRAIN_doc_1.txt\t0\t10\tEconomic\tHello\n"
                "EN_TRAIN_doc_2.txt\t0\t10\t-\tWorld\n",
                encoding="utf-8",
            )
            paras = ct9_data.load_lang_annotations(td, "BG")
            self.assertEqual([p.doc for p in paras], ["BG_TRAIN_doc_1.txt"])
            self.assertEqual(paras[0].frames, ("Economic",))

    def test_real_annotations_counts_per_lang(self):
        base = ROOT / "data/full-data/6_training-final-training-data"
        bg = base / "BG" / "subtask-1-annotations-with-paragraphs.txt"
        en = base / "EN" / "subtask-1-annotations-with-paragraphs.txt"
        if not bg.exists() or not en.exists():
            self.skipTest("Tracked annotation files not checked out")
        self.assertEqual(len(ct9_data.load_lang_annotations(ROOT, "BG")), 1745)
        self.assertEqual(len(ct9_data.load_lang_annotations(ROOT, "EN")), 1981)


class TestTrainUtils(unittest.TestCase):
    def test_save_if_best_semantics(self):
        saves = []
        best = -math.inf
        for ep, f1 in enumerate([0.0, 0.4, 0.4, float("nan"), 0.3, 0.5], 1):
            best = train_utils.save_if_best(f1, best, lambda ep=ep: saves.append(ep))
        self.assertEqual(saves, [1, 2, 6])
        self.assertEqual(best, 0.5)
        self.assertEqual(train_utils.save_if_best(float("inf"), best, lambda: saves.append(99)), best)

    def test_finalize_training_binds_checkpoint_identity_and_contract(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "model"
            d.mkdir()
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"weights-v1")
            best = {"epoch": 3, "f1": 0.4457}
            meta = train_utils.finalize_training(
                d, model_name="xlm-roberta-base", langs=["EN", "BG"], best=best,
                threshold=0.25, history=[{"epoch": 1}],
            )
            h = json.loads((d / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(h["best"]["epoch"], 3)
            self.assertEqual(h["best"]["threshold"], 0.25)
            self.assertEqual(h["best"]["weights_sha256"], meta["weights_sha256"])
            self.assertIn("doc_stratified_split", h["best"]["val_split"])
            self.assertEqual(train_utils.verify_model_contract(d, "BG")["langs"], ["EN", "BG"])

            # Tamper with the weights -> identity check must fail
            (d / "model.safetensors").write_bytes(b"weights-v2")
            with self.assertRaises(ValueError):
                train_utils.verify_model_contract(d, "EN")

    def test_model_contract_rejects_unknown_lang_and_missing_meta(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "model"
            d.mkdir()
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"w")
            with self.assertRaises(ValueError):
                train_utils.verify_model_contract(d, "EN")  # missing training_meta.json
            train_utils.finalize_training(d, model_name="m", langs=["EN"], best={"epoch": 1, "f1": 0.1},
                                          threshold=0.25, history=[])
            with self.assertRaises(ValueError):
                train_utils.verify_model_contract(d, "BG")

    def test_plan_eval_blocks_en_llm_ckpt_for_bg_and_marks_single_model(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "model"
            d.mkdir()
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"w")
            train_utils.finalize_training(d, model_name="m", langs=["EN", "BG"],
                                          best={"epoch": 1, "f1": 0.1}, threshold=0.25, history=[])
            ckpt = Path(td) / "llm.json"
            ckpt.write_text("[]", encoding="utf-8")
            plan = train_utils.plan_eval(d, "BG", llm_ckpt=ckpt)
            self.assertFalse(plan["can_fuse"])
            self.assertIsNone(plan["llm_ckpt"])
            self.assertIn("single-model", plan["reason"])
            plan_en = train_utils.plan_eval(d, "EN", llm_ckpt=ckpt)
            self.assertTrue(plan_en["can_fuse"])
            plan_missing = train_utils.plan_eval(d, "EN", llm_ckpt=Path(td) / "missing.json")
            self.assertFalse(plan_missing["can_fuse"])


class TestLLMCheckpoint(unittest.TestCase):
    def test_load_done_ckpt_filters_error_rows_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.json"
            rows = [
                {"id": "1", "gold": ["A"], "pred": ["A"], "raw": "ok"},
                {"id": "2", "gold": [], "pred": [], "raw": "ERROR: 402"},
                {"id": "3", "gold": ["A"], "pred": ["A"], "raw": "ok"},
            ]
            p.write_text(json.dumps(rows), encoding="utf-8")
            done = llm_ckpt.load_done_ckpt(p)
            self.assertEqual(sorted(done), ["1", "3"])
            picks = ["1", "2", "3"]
            self.assertEqual([i for i in picks if i not in done], ["2"])
            rows.append({"id": "1", "gold": [], "pred": [], "raw": "ok"})
            p.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                llm_ckpt.load_done_ckpt(p)

    def test_runners_wire_filtered_loader(self):
        import llm_zeroshot
        self.assertIs(llm_zeroshot.load_done_ckpt, llm_ckpt.load_done_ckpt)
        try:
            import llm_fewshot
        except ImportError:
            self.skipTest("transformers not installed")
        self.assertIs(llm_fewshot.load_done_ckpt, llm_ckpt.load_done_ckpt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
