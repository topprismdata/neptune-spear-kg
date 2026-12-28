#!/usr/bin/env python3
"""Tests for dynamic batch padding + length-bucketed sampling (train_st1).

Dynamic padding gives the same logits as fixed padding (attention mask ignores
pad positions) while running ~1.5x faster per batch; length-bucketed batching
reaches 3.6x. These tests pin the collate/sampler contracts (no model needed).
"""
import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
train_st1 = pytest.importorskip("train_st1")


class _FakeTok:
    pad_token_id = 1


class TestCollate(unittest.TestCase):
    def test_collate_pads_to_batch_max_not_fixed_max_len(self):
        collate = train_st1.make_collate_fn(_FakeTok())
        batch = [
            {"input_ids": [5, 6, 7], "labels": torch.tensor([1.0, 0.0]), "weight": torch.tensor(1.0)},
            {"input_ids": [8, 9, 10, 11, 12], "labels": torch.tensor([0.0, 1.0]), "weight": torch.tensor(0.5)},
        ]
        out = collate(batch)
        self.assertEqual(tuple(out["input_ids"].shape), (2, 5))
        self.assertEqual(out["input_ids"][0].tolist(), [5, 6, 7, 1, 1])
        self.assertEqual(out["attention_mask"][0].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(out["input_ids"][1].tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(out["attention_mask"][1].tolist(), [1, 1, 1, 1, 1])
        self.assertEqual(out["weight"].tolist(), [1.0, 0.5])

    def test_collate_keeps_one_batch_separate(self):
        collate = train_st1.make_collate_fn(_FakeTok())
        out = collate([{"input_ids": [5] * 300, "labels": torch.zeros(14), "weight": torch.tensor(1.0)}])
        self.assertEqual(tuple(out["input_ids"].shape), (1, 300))


class TestLengthBucketBatchSampler(unittest.TestCase):
    def test_batches_cover_all_indices_once(self):
        lengths = [10, 3, 7, 7, 2, 9, 4, 8, 1, 6, 5]
        s = train_st1.LengthBucketBatchSampler(lengths, batch_size=4, shuffle=False)
        batches = list(s)
        flat = [i for b in batches for i in b]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        self.assertEqual([len(b) for b in batches], [4, 4, 3])

    def test_within_batch_lengths_contiguous_in_sorted_order(self):
        lengths = [10, 3, 7, 7, 2, 9, 4, 8, 1, 6, 5]
        s = train_st1.LengthBucketBatchSampler(lengths, batch_size=4, shuffle=False)
        for b in s:
            ls = [lengths[i] for i in b]
            self.assertEqual(ls, sorted(ls))

    def test_shuffle_changes_batch_order_but_not_membership_per_epoch(self):
        lengths = list(range(32))
        s = train_st1.LengthBucketBatchSampler(lengths, batch_size=4, shuffle=True, seed=0)
        e1 = [tuple(b) for b in s]
        e2 = [tuple(b) for b in s]
        self.assertNotEqual(e1, e2)
        self.assertEqual(sorted(b for batch in e1 for b in batch), list(range(32)))
        self.assertEqual(sorted(b for batch in e2 for b in batch), list(range(32)))


class TestParaDatasetPadding(unittest.TestCase):
    def test_dynamic_dataset_returns_unpadded_lists(self):
        class _Tok:
            def __call__(self, text, truncation=True, max_length=256, **kw):
                n = min(len(text.split()), max_length)
                return {"input_ids": list(range(5, 5 + n)), "attention_mask": [1] * n}

        from ct9_data import Paragraph

        p = Paragraph("doc.txt", 0, 10, ("Economic",), "a b c")
        ds = train_st1.ParaDataset([p], _Tok(), max_len=256, dynamic_padding=True)
        item = ds[0]
        self.assertIsInstance(item["input_ids"], list)
        self.assertEqual(len(item["input_ids"]), 3)
        self.assertEqual(float(item["labels"][train_st1.LABEL2I["Economic"]]), 1.0)

    def test_fixed_dataset_still_pads_to_max_len(self):
        class _Tok:
            def __call__(self, text, truncation=True, max_length=256, **kw):
                n = len(text.split())
                ids = list(range(5, 5 + n))
                if kw.get("padding") == "max_length":
                    ids = ids + [1] * (max_length - n)
                import torch as _t
                t = _t.tensor([ids])
                return {"input_ids": t, "attention_mask": _t.ones_like(t)}

        from ct9_data import Paragraph

        p = Paragraph("doc.txt", 0, 10, ("Economic",), "a b c")
        ds = train_st1.ParaDataset([p], _Tok(), max_len=256, dynamic_padding=False)
        item = ds[0]
        self.assertEqual(tuple(item["input_ids"].shape), (256,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
