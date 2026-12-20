#!/usr/bin/env python3
"""Controlled 8,000-train / 2,000-val Official Holdout Benchmark (ONSO v4.7 vs v5.0)
& Explainable SBO/ACH Diagnostics Report Generator.
"""

import importlib.util
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE_DIR = Path("/Users/ghb/neptune-spear-kg/benchmarks/crunchdao_sb")
LIVE_DIR = BASE_DIR / "live" / "structural-break-real-time-onso-v44"
REPORT_PATH = Path("/Users/ghb/neptune-spear-kg/reports/sbo_ach_diagnostics_v50.md")


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compute_ts_auc(preds_list, taus, subset_indices=None):
    if subset_indices is not None:
        preds_list = [preds_list[i] for i in subset_indices]
        taus = [taus[i] for i in subset_indices]
    if not preds_list:
        return float("nan")
    max_t = max(len(p) for p in preds_list)
    aucs, weights = [], []
    for t in range(max_t):
        yt, pt = [], []
        for p, tau in zip(preds_list, taus):
            if t < len(p):
                yt.append(1 if (tau is not None and t >= tau) else 0)
                pt.append(p[t])
        if len(set(yt)) == 2:
            aucs.append(roc_auc_score(yt, pt))
            weights.append(len(yt))
    return float(np.average(aucs, weights=weights)) if aucs else float("nan")


def main():
    sys.path.insert(0, str(LIVE_DIR))
    from sbo_engine import ACHEvidenceEngine, DGPRegimeProfiler, REGIME_NAMES

    m47 = load_mod("m47", BASE_DIR / "main_v47_backup.py")
    m50 = load_mod("m50", LIVE_DIR / "main.py")

    t0 = time.perf_counter()
    X_tr = pd.read_parquet(LIVE_DIR / "data" / "X_train.parquet")
    y_tr = pd.read_parquet(LIVE_DIR / "data" / "y_train_index.parquet")
    print(f"Loaded official 10,000-series dataset in {time.perf_counter() - t0:.1f}s")

    def build_ds(id_slice):
        sub = X_tr.loc[id_slice]
        ds = []
        for sid, grp in sub.groupby(level=0):
            pv = grp["period"].to_numpy()
            vv = grp["value"].to_numpy(dtype=np.float64)
            ti = int(y_tr.loc[sid, "tau_index"])
            ds.append((int(sid), vv[pv == 1], vv[pv == 2], None if ti < 0 else ti))
        return ds

    tr_ds = build_ds(y_tr.index[:8000])
    va_ds = build_ds(y_tr.index[8000:10000])
    va_taus = [s[3] for s in va_ds]
    print(f"Split: Train={len(tr_ds)} series | Val={len(va_ds)} series")

    # Profile validation regimes & collect ACH hypothesis attributions on true breaks
    va_regimes = []
    hyp_counts_break = Counter()
    hyp_counts_nobreak = Counter()
    for s in va_ds:
        eng = ACHEvidenceEngine(s[1])
        va_regimes.append(eng.profiler.dominant_regime)
        for pt in s[2]:
            eng.update(pt)
        exp = eng.explain_current_state()
        if s[3] is not None:
            hyp_counts_break[exp["top_hypothesis"]] += 1
        else:
            hyp_counts_nobreak[exp["top_hypothesis"]] += 1

    regime_counts = Counter(va_regimes)
    print("Val DGP Regime distribution:", dict(regime_counts))

    results = {}
    for label, mod in [("ONSO_v4.7", m47), ("ONSO_v5.0", m50)]:
        with tempfile.TemporaryDirectory() as td:
            t0 = time.perf_counter()
            mod.train(tr_ds, td)
            t_tr = time.perf_counter() - t0

            t0 = time.perf_counter()
            gen = mod.infer([(s[1], iter(s[2])) for s in va_ds], td)
            next(gen)
            preds, n_pts = [], 0
            for s in va_ds:
                n = len(s[2])
                preds.append([next(gen) for _ in range(n)])
                n_pts += n
            t_inf = time.perf_counter() - t0

            # Determinism check on first 20 val series
            g2 = mod.infer([(s[1], iter(s[2])) for s in va_ds[:20]], td)
            next(g2)
            p2 = [[next(g2) for _ in range(len(s[2]))] for s in va_ds[:20]]
            det_diff = float(max(np.max(np.abs(np.array(preds[i]) - np.array(p2[i]))) for i in range(20)))

            overall = compute_ts_auc(preds, va_taus)
            per_regime = {}
            for rname in REGIME_NAMES:
                idxs = [i for i, r in enumerate(va_regimes) if r == rname]
                per_regime[rname] = (len(idxs), compute_ts_auc(preds, va_taus, idxs))

            throughput = n_pts / t_inf
            results[label] = {
                "overall": overall,
                "per_regime": per_regime,
                "t_train": t_tr,
                "t_infer": t_inf,
                "throughput": throughput,
                "det_diff": det_diff,
            }
            print(
                f"{label:10s} | 2k Holdout TS-AUC = {overall * 100:5.2f}% | "
                f"train={t_tr:.1f}s | infer={t_inf:.1f}s ({throughput:,.0f} pts/s 1-core) | det={det_diff}"
            )

    # Write SBO/ACH Diagnostics Report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    r47, r50 = results["ONSO_v4.7"], results["ONSO_v5.0"]
    gain = (r50["overall"] - r47["overall"]) * 100.0
    lines = [
        "# SBO v1.0 & ONSO v5.0 — Controlled 8k/2k Official CV & ACH Diagnostic Report",
        "",
        f"- **Validation Split**: Official CrunchDAO `X_train.parquet` (`ID 0..7999` train, `ID 8000..9999` holdout = **2,000 real series**)",
        f"- **ONSO v4.7 (Baseline, Cloud 60.82%)**: **{r47['overall']*100:.2f}%** TS-AUC (`{r47['throughput']:,.0f}` pts/s 1-core)",
        f"- **ONSO v5.0 (SBO Regime-Gated MoE)**: **{r50['overall']*100:.2f}%** TS-AUC (`{r50['throughput']:,.0f}` pts/s 1-core, det_diff=`{r50['det_diff']}`)",
        f"- **Net Controlled Gain**: **`{gain:+.2f}%`** TS-AUC",
        "",
        "## 1. Per-Regime TS-AUC Breakdown (SBO DGP Taxonomy)",
        "",
        "| DGP Regime | Val Series | ONSO v4.7 TS-AUC | ONSO v5.0 TS-AUC | Delta |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for rname in REGIME_NAMES:
        cnt, auc47 = r47["per_regime"][rname]
        _, auc50 = r50["per_regime"][rname]
        d = (auc50 - auc47) * 100.0 if np.isfinite(auc47) and np.isfinite(auc50) else float("nan")
        lines.append(f"| `{rname}` | {cnt} | {auc47*100:.2f}% | {auc50*100:.2f}% | {d:+.2f}% |")

    lines += [
        "",
        "## 2. 5-Hypothesis ACH Attribution on True Breaks (Val 2,000 Series)",
        "",
        "| Break Hypothesis | Top Trigger on True Breaks | Top Trigger on No-Break Series |",
        "| :--- | :---: | :---: |",
    ]
    for h in [
        "H1_LEVEL_BREAK",
        "H2_SCALE_TAIL_BREAK",
        "H3_DYNAMICS_BREAK",
        "H4_VOL_STRUCTURE_BREAK",
        "H5_SHAPE_DISTORTION",
    ]:
        lines.append(f"| `{h}` | {hyp_counts_break[h]} | {hyp_counts_nobreak[h]} |")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {REPORT_PATH}")


if __name__ == "__main__":
    main()
