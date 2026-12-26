#!/usr/bin/env python3
"""Tests for Task 9 ST1 unlabeled-split loader, submission writer/validator and predict CLI.
Stdlib-only: torch/transformers are imported lazily inside predict_probs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ct9_data  # noqa: E402
import ct9_submission  # noqa: E402
import predict_st1  # noqa: E402
import train_utils  # noqa: E402

FRAMES = ct9_data.FRAMES14
RAW_TITLE = "Test article title"
PARAS = ["First paragraph body.", "Second paragraph body here.", "Third para."]


def _build_doc():
    """Return (raw_text_lf, [(true_start, true_end), ...]) for a CRLF-on-disk doc."""
    parts = [RAW_TITLE]
    spans = []
    pos = len(RAW_TITLE)
    for p in PARAS:
        pos += 2  # blank line => "\n\n" in text mode
        spans.append((pos, pos + len(p)))
        pos += len(p)
        parts.append(p)
    raw_lf = "\n\n".join(parts)
    return raw_lf, spans


def _write_crlf(path: Path, text_lf: str) -> None:
    path.write_bytes(text_lf.replace("\n", "\r\n").encode("utf-8"))


class TestUnlabeledLoader(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.raw_dir = self.root / "raw-documents"
        self.raw_dir.mkdir()
        self.raw_lf, self.spans = _build_doc()
        _write_crlf(self.raw_dir / "EN_D_DEV_1.txt", self.raw_lf)

    def tearDown(self):
        self.td.cleanup()

    def _participant(self, rows):
        p = self.root / "participant.txt"
        p.write_text("".join(f"{d}\t{s}\t{e}\n" for d, s, e in rows), encoding="utf-8")
        return p

    def test_true_offsets_auto_picks_given(self):
        rows = [("EN_D_DEV_1.txt", s, e) for s, e in self.spans]
        paras, modes = ct9_data.load_test_paragraphs(self._participant(rows), self.raw_dir)
        self.assertEqual([p.text for p in paras], PARAS)
        self.assertEqual([(p.start, p.end) for p in paras], self.spans)  # echoes given offsets
        self.assertEqual(modes, {"EN_D_DEV_1.txt": "given"})

    def test_inflated_offsets_auto_picks_recover_and_echoes_original(self):
        inflated = [(s + 2 * i, e + 2 * i) for i, (s, e) in enumerate(self.spans)]
        rows = [("EN_D_DEV_1.txt", s, e) for s, e in inflated]
        paras, modes = ct9_data.load_test_paragraphs(self._participant(rows), self.raw_dir)
        self.assertEqual([p.text for p in paras], PARAS)
        self.assertEqual([(p.start, p.end) for p in paras], inflated)  # raw participant offsets echoed
        self.assertEqual(modes, {"EN_D_DEV_1.txt": "recover"})

    def test_missing_raw_doc_raises(self):
        p = self._participant([("EN_D_DEV_999.txt", 0, 5)])
        with self.assertRaises(ValueError):
            ct9_data.load_test_paragraphs(p, self.raw_dir)

    def test_crlf_coordinate_offsets_auto_picks_raw(self):
        # Official trial convention: offsets are in the CRLF-preserving raw text
        raw_crlf = self.raw_lf.replace("\n", "\r\n")
        spans = []
        for p in PARAS:
            s = raw_crlf.find(p)
            spans.append((s, s + len(p)))
        rows = [("EN_D_DEV_1.txt", s, e) for s, e in spans]
        paras, modes = ct9_data.load_test_paragraphs(self._participant(rows), self.raw_dir)
        self.assertEqual([p.text for p in paras], PARAS)
        self.assertEqual(modes, {"EN_D_DEV_1.txt": "raw"})
        self.assertEqual([(p.start, p.end) for p in paras], spans)

    def test_empty_slice_raises(self):
        p = self._participant([("EN_D_DEV_1.txt", 99999, 100010)])
        with self.assertRaises(ValueError):
            ct9_data.load_test_paragraphs(p, self.raw_dir, offset_mode="given")


class TestSubmission(unittest.TestCase):
    def _rows(self):
        return [ct9_data.TestParagraph("EN_D_TEST_1.txt", 0, 10, "a"),
                ct9_data.TestParagraph("EN_D_TEST_1.txt", 12, 22, "b")]

    def test_write_then_validate_ok_with_none_line(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            part = td / "participant.txt"
            part.write_text("EN_D_TEST_1.txt\t0\t10\nEN_D_TEST_1.txt\t12\t22\n", encoding="utf-8")
            out = td / "submission.txt"
            preds = [frozenset({"Political", "Economic"}), frozenset()]
            ct9_submission.write_submission(out, self._rows(), preds)
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "EN_D_TEST_1.txt\t0\t10\tEconomic\tPolitical")  # canonical order
            self.assertEqual(lines[1], "EN_D_TEST_1.txt\t12\t22\t")  # NONE => trailing-tab empty field (official gold style)
            self.assertEqual(ct9_submission.validate_submission(out, part), [])

    def test_write_run_meta_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "submission.txt"
            p = ct9_submission.write_run_meta(out, {"lang": "EN", "offset_mode_counts": {"raw": 2}})
            self.assertEqual(p.name, "submission.txt.meta.json")
            payload = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(payload["offset_mode_counts"], {"raw": 2})

    def test_validate_catches_corruptions(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            part = td / "participant.txt"
            part.write_text("EN_D_TEST_1.txt\t0\t10\nEN_D_TEST_1.txt\t12\t22\n", encoding="utf-8")
            good = ["EN_D_TEST_1.txt\t0\t10\tEconomic", "EN_D_TEST_1.txt\t12\t22\tPolitical"]

            def check(lines):
                sub = td / "sub.txt"
                sub.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return ct9_submission.validate_submission(sub, part)

            self.assertEqual(check(good), [])
            self.assertTrue(check(good[:1]))  # missing row
            self.assertTrue(check(good + ["EN_D_TEST_1.txt\t30\t40"]) )  # extra row
            self.assertTrue(check(list(reversed(good))))  # order mismatch
            self.assertTrue(check(["EN_D_TEST_1.txt\t0\t11\tEconomic", good[1]]))  # offset mismatch
            self.assertTrue(check(["EN_D_TEST_1.txt\t0\t10\tNotAFrame", good[1]]))  # unknown frame
            self.assertTrue(check(["EN_D_TEST_1.txt\t0\t10\tEconomic\tEconomic", good[1]]))  # dup frame
            self.assertTrue(check(["EN_D_TEST_1.txt\t0\t10\tEconomic", ""]))  # blank line


class TestPostProcessing(unittest.TestCase):
    def test_frames_from_probs_strict_threshold(self):
        row = [0.0] * len(FRAMES)
        row[0] = 0.5  # equal to threshold => excluded (strict >)
        row[1] = 0.51
        out = ct9_submission.frames_from_probs([row], 0.5)
        self.assertEqual(out, [frozenset({FRAMES[1]})])

    def test_fuse_union_hi(self):
        row = [0.1] * len(FRAMES)
        row[2] = 0.9
        out = ct9_submission.fuse_union_hi([row], [frozenset({FRAMES[3]})], hi=0.5)
        self.assertEqual(out, [frozenset({FRAMES[2], FRAMES[3]})])

    def test_unknown_frame_raises(self):
        with self.assertRaises(ValueError):
            ct9_submission.fuse_union_hi([[0.0] * len(FRAMES)], [frozenset({"Bogus"})])
        with self.assertRaises(ValueError):
            ct9_submission.write_submission(
                "unused.txt", [ct9_data.TestParagraph("d", 0, 1, "t")], [{"Bogus"}]
            )


class TestPredictCli(unittest.TestCase):
    def _make_model(self, d: Path, with_meta=True):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"weights")
        if with_meta:
            train_utils.finalize_training(d, model_name="m", langs=["EN"], best={"epoch": 1, "f1": 0.4},
                                          threshold=0.25, history=[])

    def test_dry_run_ok_and_contract_failure(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = td / "raw"
            raw.mkdir()
            text, spans = _build_doc()
            _write_crlf(raw / "EN_D_DEV_1.txt", text)
            part = td / "participant.txt"
            part.write_text("".join(f"EN_D_DEV_1.txt\t{s}\t{e}\n" for s, e in spans), encoding="utf-8")
            model = td / "model"
            self._make_model(model)
            rc = predict_st1.main([
                "--model-dir", str(model), "--lang", "EN", "--participant", str(part),
                "--raw-dir", str(raw), "--threshold", "0.5", "--out", str(td / "out.txt"), "--dry-run",
            ])
            self.assertEqual(rc, 0)
            bad = td / "bad_model"
            self._make_model(bad, with_meta=False)
            with self.assertRaises(SystemExit):
                predict_st1.main([
                    "--model-dir", str(bad), "--lang", "EN", "--participant", str(part),
                    "--raw-dir", str(raw), "--threshold", "0.5", "--out", str(td / "out.txt"), "--dry-run",
                ])

    def test_load_llm_preds_requires_full_coverage_and_filters_error(self):
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "llm.json"
            rows = [{"id": 0, "pred": ["Economic"], "raw": "[]"},
                    {"id": 1, "pred": [], "raw": "ERROR: 429"}]
            ck.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                predict_st1.load_llm_preds(ck, 2)  # id 1 is ERROR => missing
            rows[1]["pred"] = ["Political"]
            rows[1]["raw"] = '["Political"]'
            ck.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(predict_st1.load_llm_preds(ck, 2),
                             [frozenset({"Economic"}), frozenset({"Political"})])


if __name__ == "__main__":
    unittest.main(verbosity=2)
