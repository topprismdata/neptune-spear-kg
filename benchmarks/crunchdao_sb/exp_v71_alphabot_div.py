#!/usr/bin/env python3
"""Controlled Experiment A (DSE v7.1-Fa):
Test exact O(1) 16-bin Equiprobable Quantile Distributional Divergences
(Alphabot 1st-place block: KS, Anderson-Darling, Wasserstein-1, JSD, Hellinger, Entropy)
on BOTH raw x and AR(12)-whitened u12 (cumulative + EWMA alpha=0.025)
on the locked 8,000-train / 2,000-val official ADIA Lab Real-Time holdout.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import ACHEvidenceEngine, DGPRegimeProfiler, N_FEATURES

DATA_DIR = os.path.join(LIVE_DIR, "data")
SAMPLE_STEPS = (10, 25, 50, 100, 150, 200, 300, 400, 500, 650, 800, 950)
K_BINS = 16
P_UNIF = np.full(K_BINS, 1.0 / K_BINS, dtype=np.float64)
P_CDF = np.cumsum(P_UNIF)[:-1]  # 15 interior points
AD_DENOM = P_CDF * (1.0 - P_CDF)
LOG_K = math.log(K_BINS)


def _div_stats_from_counts(counts: np.ndarray, total: float, smooth: float = 0.5) -> tuple:
    q = (counts + smooth) / (total + K_BINS * smooth)
    q_cdf = np.cumsum(q)[:-1]
    diff = q_cdf - P_CDF
    adiff = np.abs(diff)
    ks = float(adiff.max())
    w1 = float(adiff.mean())
    ad = float(np.sum((diff * diff) / AD_DENOM))
    m = 0.5 * (q + P_UNIF)
    jsd = float(0.5 * np.sum(q * np.log(q / m) + P_UNIF * np.log(P_UNIF / m)))
    hell = float(math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(q * P_UNIF))))))
    ent_diff = float(-np.sum(q * np.log(q)) - LOG_K)
    return ks, w1, ad, jsd, hell, ent_diff


def extract_63_plus_24div(xh: np.ndarray, xo: np.ndarray, steps=SAMPLE_STEPS):
    """Extract original 63 SBO+ACH features + 24 O(1) Alphabot divergence features at target steps."""
    eng = ACHEvidenceEngine(xh)
    p = eng.profiler

    # Precompute 15 interior quantile edges for x_hist and u_hist (exact equiprobable bins!)
    qs = np.linspace(1.0 / K_BINS, 1.0 - 1.0 / K_BINS, K_BINS - 1)
    edges_x = np.quantile(xh, qs)
    edges_u = np.quantile(p.uh_sorted, qs)

    cx_cum = np.zeros(K_BINS, dtype=np.float64)
    cu_cum = np.zeros(K_BINS, dtype=np.float64)
    cx_ew = np.zeros(K_BINS, dtype=np.float64)
    cu_ew = np.zeros(K_BINS, dtype=np.float64)
    ew_tot = 0.0
    alpha = 0.025
    one_m = 1.0 - alpha

    step_set = set(steps)
    max_s = max(steps)
    out = {}

    for t_idx, val in enumerate(xo):
        if t_idx > max_s:
            break
        f63 = eng.update(val)
        # last_v7_micro[3] is u12
        u12 = float(eng.last_v7_micro[3])
        bx = int(np.searchsorted(edges_x, val))
        bu = int(np.searchsorted(edges_u, u12))

        cx_cum[bx] += 1.0
        cu_cum[bu] += 1.0
        cx_ew *= one_m
        cu_ew *= one_m
        cx_ew[bx] += alpha
        cu_ew[bu] += alpha
        ew_tot = ew_tot * one_m + alpha

        if t_idx in step_set:
            t_f = float(t_idx + 1)
            d_xc = _div_stats_from_counts(cx_cum, t_f, smooth=0.5)
            d_uc = _div_stats_from_counts(cu_cum, t_f, smooth=0.5)
            # Scale EWMA to effective sample size ~ 1/alpha = 40
            eff = ew_tot / alpha
            d_xe = _div_stats_from_counts(cx_ew / alpha, eff, smooth=0.5)
            d_ue = _div_stats_from_counts(cu_ew / alpha, eff, smooth=0.5)
            div24 = np.array(d_xc + d_uc + d_xe + d_ue, dtype=np.float64)
            out[t_idx] = (np.asarray(f63, dtype=np.float64), div24)
    return out


def eval_ts_auc(y_by_t, p_by_t):
    aucs = {}
    tot_w = 0.0
    tot_s = 0.0
    for t in SAMPLE_STEPS:
        yt = np.asarray(y_by_t[t])
        pt = np.asarray(p_by_t[t])
        if len(np.unique(yt)) < 2:
            continue
        a = roc_auc_score(yt, pt)
        aucs[t] = a
        tot_w += len(yt)
        tot_s += a * len(yt)
    return tot_s / max(1.0, tot_w), aucs


def main():
    t0 = time.time()
    print("Loading official 10,000-series dataset...")
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X_train.parquet"))
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y_train_index.parquet"))
    tau_map = {}
    for sid, row in y_df.iterrows():
        v = row.iloc[0]
        tau_map[int(sid)] = None if (pd.isna(v) or int(v) < 0) else int(v)

    vals = X_df["value"].to_numpy(dtype=np.float64)
    pers = X_df["period"].to_numpy()
    ids = X_df.index.get_level_values(0).to_numpy()
    splits = np.flatnonzero(np.diff(ids)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(ids)]])

    # Locked 8,000 train / 2,000 val split (exact same seed=42 as all prior experiments)
    n_series = len(starts)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n_series)
    tr_set = set(perm[:8000].tolist())
    va_set = set(perm[8000:].tolist())

    Xtr_63, Xtr_87, ytr, ttr = [], [], [], []
    Xva_63, Xva_87, yva, tva = [], [], [], []

    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]
        pr = pers[s:e]
        xh = v[pr == 1]
        xo = v[pr == 2]
        tau = tau_map.get(sid)
        feats = extract_63_plus_24div(xh, xo)
        is_tr = idx in tr_set
        for t_idx, (f63, d24) in feats.items():
            lbl = 1 if (tau is not None and t_idx >= tau) else 0
            f87 = np.concatenate([f63, d24])
            if is_tr:
                Xtr_63.append(f63)
                Xtr_87.append(f87)
                ytr.append(lbl)
                ttr.append(t_idx)
            else:
                Xva_63.append(f63)
                Xva_87.append(f87)
                yva.append(lbl)
                tva.append(t_idx)
        if (idx + 1) % 2000 == 0:
            print(f"  Extracted {idx+1}/{n_series} series ({time.time()-t0:.1f}s)")

    Xtr_63 = np.asarray(Xtr_63, dtype=np.float32)
    Xtr_87 = np.asarray(Xtr_87, dtype=np.float32)
    ytr = np.asarray(ytr, dtype=np.int32)
    ttr = np.asarray(ttr, dtype=np.int32)
    Xva_63 = np.asarray(Xva_63, dtype=np.float32)
    Xva_87 = np.asarray(Xva_87, dtype=np.float32)
    yva = np.asarray(yva, dtype=np.int32)
    tva = np.asarray(tva, dtype=np.int32)
    np.savez_compressed("/tmp/v71_div_cache.npz", Xtr_87=Xtr_87, ytr=ytr, ttr=ttr, Xva_87=Xva_87, yva=yva, tva=tva)

    print(f"Shapes: tr={Xtr_87.shape}, va={Xva_87.shape} | elapsed={time.time()-t0:.1f}s")

    for name, Xtr, Xva in [("Baseline 63-feat (v6.1)", Xtr_63, Xva_63), ("+24 Alphabot O(1) Div (87-feat)", Xtr_87, Xva_87)]:
        hgb1 = HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42)
        hgb2 = HistGradientBoostingClassifier(max_iter=260, max_depth=7, learning_rate=0.04, min_samples_leaf=60, l2_regularization=5.0, random_state=137)
        hgb1.fit(Xtr, ytr)
        hgb2.fit(Xtr, ytr)
        p = 0.55 * hgb1.predict_proba(Xva)[:, 1] + 0.45 * hgb2.predict_proba(Xva)[:, 1]
        y_by_t = {t: yva[tva == t] for t in SAMPLE_STEPS}
        p_by_t = {t: p[tva == t] for t in SAMPLE_STEPS}
        w_auc, per_t = eval_ts_auc(y_by_t, p_by_t)
        print(f"\n=== {name} ===")
        print(f"  Weighted TS-AUC (8k/2k locked): {w_auc*100:.4f}%")
        print("  By horizon:", " | ".join([f"t={t}:{per_t[t]*100:.2f}%" for t in (10, 50, 100, 200, 400, 650, 950) if t in per_t]))


if __name__ == "__main__":
    main()
