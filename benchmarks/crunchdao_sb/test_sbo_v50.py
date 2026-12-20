import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

LIVE_DIR = Path("/Users/ghb/neptune-spear-kg/benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44")
SCHEMA_PATH = Path("/Users/ghb/neptune-spear-kg/ontology/sbo_schema.json")


class TestSBOV50(unittest.TestCase):
    def test_sbo_schema_structure(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["ontology"]["id"], "SBO")
        self.assertEqual(schema["ontology"]["version"], "1.0.0")
        self.assertEqual(
            set(schema["dgp_regimes"].keys()),
            {"R1_LINEAR_AR", "R2_GARCH_VOL", "R3_HEAVY_TAIL", "R4_WEAK_NOISE"},
        )
        self.assertEqual(
            set(schema["break_hypotheses"].keys()),
            {
                "H1_LEVEL_BREAK",
                "H2_SCALE_TAIL_BREAK",
                "H3_DYNAMICS_BREAK",
                "H4_VOL_STRUCTURE_BREAK",
                "H5_SHAPE_DISTORTION",
            },
        )
        self.assertEqual(sum(h["feature_count"] for h in schema["break_hypotheses"].values()), 35)
        self.assertEqual(schema["context_features"]["feature_count"], 3)
        self.assertTrue(schema["routing_policy"]["logit_alignment"])
        self.assertEqual(schema["routing_policy"]["softmax_temp"], 0.7)
        self.assertEqual(schema["routing_policy"]["global_weight"], 0.5)
        self.assertEqual(schema["routing_policy"]["min_regime_samples"], 200)

    def test_profiler_identifies_four_synthetic_regimes(self):
        sys.path.insert(0, str(LIVE_DIR))
        from sbo_engine import DGPRegimeProfiler, REGIME_NAMES

        rng = np.random.RandomState(42)
        n = 1500
        # 1. R1_LINEAR_AR: strong AR(1) phi=0.75
        x_ar = np.zeros(n)
        for i in range(1, n):
            x_ar[i] = 0.75 * x_ar[i - 1] + rng.randn()
        # 2. R2_GARCH_VOL: GARCH(1,1) volatility clustering
        x_garch = np.zeros(n)
        h = np.ones(n)
        for i in range(1, n):
            h[i] = 0.05 + 0.20 * (x_garch[i - 1] ** 2) + 0.75 * h[i - 1]
            x_garch[i] = np.sqrt(h[i]) * rng.randn()
        # 3. R3_HEAVY_TAIL: i.i.d. Student-t df=3 (kurtosis >> 3, zero AR/GARCH)
        x_heavy = rng.standard_t(df=3, size=n)
        # 4. R4_WEAK_NOISE: Gaussian white noise
        x_noise = rng.randn(n)

        for x_seq, expected in [
            (x_ar, "R1_LINEAR_AR"),
            (x_garch, "R2_GARCH_VOL"),
            (x_heavy, "R3_HEAVY_TAIL"),
            (x_noise, "R4_WEAK_NOISE"),
        ]:
            prof = DGPRegimeProfiler(x_seq)
            self.assertEqual(len(prof.regime_probs), 4)
            self.assertAlmostEqual(sum(prof.regime_probs), 1.0, places=6)
            self.assertIn(prof.dominant_regime, REGIME_NAMES)
            self.assertEqual(prof.dominant_regime, expected, f"Expected {expected}, got {prof.dominant_regime} ({prof.regime_probs})")

    def test_profiler_edge_cases_constant_short_nan(self):
        sys.path.insert(0, str(LIVE_DIR))
        from sbo_engine import DGPRegimeProfiler

        for arr in [
            np.ones(200),
            np.array([1.0, 2.0, 3.0]),
            np.array([np.nan, np.inf, -np.inf, 1.0, 2.0]),
        ]:
            prof = DGPRegimeProfiler(arr)
            self.assertAlmostEqual(sum(prof.regime_probs), 1.0, places=6)
            self.assertTrue(all(np.isfinite(prof.regime_probs)))
            self.assertEqual(prof.dominant_regime, "R4_WEAK_NOISE")
            self.assertTrue(np.isfinite(prof.sd_e12) and prof.sd_e12 > 0)

    def test_ach_feature_count_finiteness_and_nan_sanitization(self):
        sys.path.insert(0, str(LIVE_DIR))
        from sbo_engine import ACHEvidenceEngine, N_FEATURES

        self.assertEqual(N_FEATURES, 63)
        rng = np.random.RandomState(7)
        eng = ACHEvidenceEngine(rng.randn(500))
        stream = rng.randn(100).tolist()
        stream[10] = float("nan")
        stream[50] = float("inf")
        for pt in stream:
            feats = eng.update(pt)
            self.assertEqual(len(feats), 63)
            self.assertTrue(all(np.isfinite(feats)))

    def test_ach_strict_causality(self):
        sys.path.insert(0, str(LIVE_DIR))
        from sbo_engine import ACHEvidenceEngine

        rng = np.random.RandomState(11)
        xh = rng.randn(400)
        xo_a = rng.randn(100)
        xo_b = xo_a.copy()
        xo_b[50:] = 99.0  # wild future mutation

        eng_a = ACHEvidenceEngine(xh)
        eng_b = ACHEvidenceEngine(xh)
        out_a = [eng_a.update(v) for v in xo_a]
        out_b = [eng_b.update(v) for v in xo_b]
        diff = np.max(np.abs(np.array(out_a[:50]) - np.array(out_b[:50])))
        self.assertEqual(float(diff), 0.0)

    def test_ach_explain_current_state_detects_variance_break(self):
        sys.path.insert(0, str(LIVE_DIR))
        from sbo_engine import ACHEvidenceEngine

        rng = np.random.RandomState(19)
        eng = ACHEvidenceEngine(rng.randn(800))
        for v in rng.randn(80):
            eng.update(v)
        for v in rng.randn(120) * 3.0:
            eng.update(v)
        exp = eng.explain_current_state()
        self.assertIn("dominant_regime", exp)
        self.assertIn("regime_probs", exp)
        self.assertEqual(
            set(exp["hypothesis_scores"].keys()),
            {
                "H1_LEVEL_BREAK",
                "H2_SCALE_TAIL_BREAK",
                "H3_DYNAMICS_BREAK",
                "H4_VOL_STRUCTURE_BREAK",
                "H5_SHAPE_DISTORTION",
            },
        )
        self.assertEqual(exp["top_hypothesis"], "H2_SCALE_TAIL_BREAK")

    def test_main_train_infer_small_sample_fallback_and_determinism(self):
        sys.path.insert(0, str(LIVE_DIR))
        import importlib
        import main as m

        importlib.reload(m)
        rng = np.random.RandomState(42)
        ds = []
        for i in range(12):
            xh = rng.randn(200)
            if i % 2 == 0:
                xo = np.concatenate([rng.randn(20), rng.randn(30) * 2.5])
                tau = 20
            else:
                xo = rng.randn(50)
                tau = None
            ds.append((i, xh.tolist(), xo.tolist(), tau))

        with tempfile.TemporaryDirectory() as td:
            m.train(ds, td)
            art = __import__("joblib").load(os.path.join(td, "model.joblib"))
            self.assertEqual(art.get("version"), "ONSO-v8.1-DualStream-ParamGRU-LegendrePIT-ZLogit")
            self.assertEqual(len(art["regime_experts"]), 4)
            for ek in art["regime_experts"]:
                self.assertIn("mu_k", ek)
                self.assertIn("sd_g", ek)

            test_ds_a = [
                (rng.randn(150).tolist(), iter(rng.randn(30).tolist())),
                (rng.randn(150).tolist(), iter([0.5])),  # 1-point online edge case
            ]
            # Save copies for determinism re-run
            xh0, xo0 = rng.randn(150).tolist(), rng.randn(30).tolist()
            xh1, xo1 = rng.randn(150).tolist(), [0.5]
            g1 = m.infer([(xh0, iter(xo0)), (xh1, iter(xo1))], td)
            next(g1)
            p1 = [next(g1) for _ in range(len(xo0) + len(xo1))]
            g2 = m.infer([(xh0, iter(xo0)), (xh1, iter(xo1))], td)
            next(g2)
            p2 = [next(g2) for _ in range(len(xo0) + len(xo1))]

            self.assertEqual(len(p1), 31)
            self.assertTrue(all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in p1))
            self.assertEqual(float(np.max(np.abs(np.array(p1) - np.array(p2)))), 0.0)

    def test_main_isolated_mode_import(self):
        cmd = [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(LIVE_DIR)!r}); import main; "
            f"assert main.INFER_PARALLELISM == 12; assert hasattr(main, 'ACHEvidenceEngine')",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Isolated import failed: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
