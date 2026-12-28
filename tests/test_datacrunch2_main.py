#!/usr/bin/env python3
"""Smoke/contract test for the DataCrunch #2 production engine (benchmarks/datacrunch2/
datacrunch-2-depressed-squirrel/main.py, ONSO-DSE v2.0).

Contract verified on a tiny synthetic slice (40 feature cols, 3 moons):
  - train() completes and persists model.joblib
  - infer() returns columns [id, moon, prediction]
  - predictions finite and within the production clip range [-10, 10]
  - two infer() calls are deterministic (identical arrays)

Run: ~/.pyenv/versions/3.10.14/bin/python3 -m unittest tests/test_datacrunch2_main.py -v
"""
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_DIR = os.path.join(ROOT, "benchmarks", "datacrunch2", "datacrunch-2-depressed-squirrel")
sys.path.insert(0, ENGINE_DIR)

N_FEATURES = 40
N_STOCKS = 200
MOONS = [1, 2, 3]


def _slice(moons, seed):
    rng = np.random.RandomState(seed)
    rows = []
    for m in moons:
        f = rng.rand(N_STOCKS, N_FEATURES).astype(np.float32)
        rows.append(pd.DataFrame(f, columns=[f"Feature_{i}" for i in range(N_FEATURES)]))
        rows[-1]["moon"] = m
        rows[-1]["id"] = np.arange(N_STOCKS) + (m - 1) * N_STOCKS
    return pd.concat(rows, ignore_index=True)


def _y_like(X, seed):
    rng = np.random.RandomState(seed)
    y = np.zeros(len(X), dtype=np.float32)
    nz = rng.rand(len(X)) < 0.12          # ~12% non-zero like the real target
    y[nz] = rng.choice([-1.0, 1.0], size=nz.sum()) * rng.uniform(0.05, 1.0, size=nz.sum())
    return pd.DataFrame({"target": y})


def _load_engine():
    """Load this engine's main.py by path under a unique module name.

    A bare `import main` resolves through sys.modules, which another test
    module (benchmarks/crunchdao_sb/test_sbo_v50.py) already populates with a
    different `main` module -> TypeError: train() takes 2 positional arguments.
    Loading by file path keeps the suite order-independent.
    """
    path = os.path.join(ENGINE_DIR, "main.py")
    spec = importlib.util.spec_from_file_location("dc2_engine_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDataCrunch2Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = _load_engine()

        cls.engine = engine
        cls.model_dir = tempfile.mkdtemp(prefix="dc2_smoke_")
        X_train = _slice(MOONS, seed=7)
        y_train = _y_like(X_train, seed=11)
        engine.train(X_train, y_train, cls.model_dir)
        cls.X_test = _slice([4], seed=13)
        cls.pred = engine.infer(cls.X_test, cls.model_dir)

    def test_model_artifact_written(self):
        self.assertTrue(os.path.isfile(os.path.join(self.model_dir, "model.joblib")))

    def test_infer_schema(self):
        self.assertEqual(list(self.pred.columns), ["id", "moon", "prediction"])
        self.assertEqual(len(self.pred), len(self.X_test))

    def test_predictions_finite_and_clipped(self):
        p = self.pred["prediction"].to_numpy()
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all(np.abs(p) <= 10.0))

    def test_infer_deterministic(self):
        pred2 = self.engine.infer(self.X_test, self.model_dir)
        np.testing.assert_array_equal(
            self.pred["prediction"].to_numpy(), pred2["prediction"].to_numpy()
        )


if __name__ == "__main__":
    unittest.main()
