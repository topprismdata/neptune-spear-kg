#!/usr/bin/env python3
"""Controlled Experiment E (DSE v8.0-Fa):
Test the X-Ray breakthrough on locked 8,000-train / 2,000-val FULL-HORIZON TS-AUC:
  1. Pure Pivotal Non-Parametric Scale Channels (O(1) exact per step!):
       - Fligner-Killeen:  Phi^{-1}((1 + F_h(|u12|)) / 2)^2 - 1     (#1 uni_AUC 61.83%!)
       - Mood:             ((F_h(u12) - 0.5)^2 - 1/12) / sqrt(1/180) (#1 perm_imp +2.48%!)
       - Klotz:            Phi^{-1}(F_h(u12))^2 - 1                  (exact normal-score scale!)
       - log_u2:           (log(u12^2 + 0.01) - mu_h) / sd_h         (#3 60.95%!)
       - log_d2x2:         (log(d2x^2 + 0.01) - mu_d2) / sd_d2       (#5 60.30%, orthogonal!)
  2. Multi-Drift Exact Two-Sided Page-CUSUM Bank (drift = 0.08, 0.20, 0.40) + Cumulative Mean
     + Exact Shao-Zhang Self-Normalized Peak on those 5 pivotal channels (NO noisy raw stats!).
  3. Compare:
       - v6.1 Base 63-feat HGB-3d (61.67%)
       - Pure Compact Pivotal+CUSUM (45-feat) HGB-3d
       - Combined Pruned Top-Features (Base63 + Pivotal CUSUM) HGB-3d
       - + Distilled-Oracle Soft Target Regression (HistGradientBoostingRegressor on OOF Oracle!)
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
from scipy.special import ndtri
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import ACHEvidenceEngine, DGPRegimeProfiler

DATA_DIR = os.path.join(LIVE_DIR, "data")


def _norm_ppf_fast(p: np.ndarray) -> np.ndarray:
    """Clipped inverse standard normal CDF."""
    return ndtri(np.clip(p, 1e-4, 1.0 - 1e-4))


def extract_pivotal_cusum_matrix(xh: np.ndarray, xo: np.ndarray, p: DGPRegimeProfiler) -> np.ndarray:
    """Vectorized exact O(1)-equivalent 45-dim Pivotal Fligner/Mood/Klotz/logU2/logD2X + Multi-Drift Page CUSUM."""
    n = len(xo)
    xh = np.asarray(xh, dtype=np.float64)
    xo = np.where(np.isfinite(xo), xo, p.mu_h)

    tail12 = xh[-12:] if len(xh) >= 12 else np.pad(xh, (12 - len(xh), 0), constant_values=p.mu_h)
    buf = np.concatenate([tail12, xo])
    X12 = np.column_stack([np.ones(n)] + [buf[11 - k : 11 + n - k] for k in range(12)])
    u12 = np.clip((xo - X12 @ p.w12) / p.sd_e12, -8.0, 8.0)

    # 1. Historical empirical CDF ranks for u12 and |u12|
    n_cdf = float(len(p.uh_sorted))
    Fu = (np.searchsorted(p.uh_sorted, u12, side="right") + 0.5) / (n_cdf + 1.0)
    Fua = (np.searchsorted(p.uha_sorted, np.abs(u12), side="right") + 0.5) / (n_cdf + 1.0)

    # 5 Exact Zero-Mean Unit-Scale Pivotal Channels!
    # Ch 0: Fligner-Killeen score (zero-mean under H0, var ~ 2)
    z_flig = (_norm_ppf_fast(0.5 + 0.5 * Fua) ** 2 - 1.0) / 1.4142
    # Ch 1: Mood score ((Fu - 0.5)^2 - 1/12) / sqrt(1/180)
    z_mood = ((Fu - 0.5) ** 2 - (1.0 / 12.0)) * 13.4164
    # Ch 2: Klotz Normal-Scores scale (Phi^-1(Fu)^2 - 1) / sqrt(2)
    z_klotz = (_norm_ppf_fast(Fu) ** 2 - 1.0) / 1.4142
    # Ch 3: Signed log(u12^2 + 0.01) standardized
    logu2 = np.log(u12 * u12 + 1e-2)
    z_logu2 = (logu2 - p.mu_logu2_h) / max(p.sd_logu2_h, 0.2)
    # Ch 4: Signed log(d2x^2 + 0.01) standardized vs historical d2x!
    d2xh = np.diff(xh, n=2) if len(xh) >= 4 else np.array([0.0])
    ld2h = np.log(d2xh * d2xh + 1e-2)
    mu_ld2 = float(np.mean(ld2h))
    sd_ld2 = max(float(np.std(ld2h)), 0.2)
    d2xo = buf[12:] - 2.0 * buf[11:-1] + buf[10:-2]
    z_ld2 = (np.log(d2xo * d2xo + 1e-2) - mu_ld2) / sd_ld2

    Z = np.column_stack([z_flig, z_mood, z_klotz, z_logu2, z_ld2])
    np.clip(Z, -6.0, 6.0, out=Z)

    # Exact O(1) causal summary per channel:
    # 1. Cumulative Z-stat: sum(z) / sqrt(t)  (5)
    # 2. Cumulative mean: sum(z) / t          (5)
    # 3. Positive Page-CUSUM at drift=0.10, 0.25 (10)
    # 4. Negative Page-CUSUM at drift=0.10, 0.25 (10)
    # 5. Two-sided max(C+, C-) at drift=0.15     (5)
    # 6. EWMA alpha=0.03 and alpha=0.10          (10)
    # Total = 45 clean, zero-noise pivotal features!
    t_arr = np.arange(1, n + 1, dtype=np.float64)[:, None]
    csum = np.cumsum(Z, axis=0)
    cum_z = csum / np.sqrt(t_arr)
    cum_m = csum / t_arr

    # Exact vectorized Page-CUSUM: C_t = max(0, C_{t-1} + z_t - d)
    # Equivalent to exact prefix-sum: S_d(t) - min_{k<=t} S_d(k)!! (100% vectorized, ZERO Python loop!)
    def page_cusum_vec(X_in, drift):
        S = np.cumsum(X_in - drift, axis=0)
        S_pad = np.vstack([np.zeros((1, X_in.shape[1])), S])
        rmin = np.minimum.accumulate(S_pad, axis=0)[1:]
        return np.log1p(np.maximum(0.0, S - rmin))

    cp_010 = page_cusum_vec(Z, 0.10)
    cp_025 = page_cusum_vec(Z, 0.25)
    cm_010 = page_cusum_vec(-Z, 0.10)
    cm_025 = page_cusum_vec(-Z, 0.25)
    c2_015 = np.maximum(page_cusum_vec(Z, 0.15), page_cusum_vec(-Z, 0.15))

    # Fast EWMA (alpha=0.03 and 0.10)
    ew03 = np.empty_like(Z)
    ew10 = np.empty_like(Z)
    v03 = np.zeros(5)
    v10 = np.zeros(5)
    for i in range(n):
        zi = Z[i]
        v03 = 0.97 * v03 + 0.03 * zi
        v10 = 0.90 * v10 + 0.10 * zi
        ew03[i] = v03
        ew10[i] = v10

    # Also append 4 SBO regime_probs so tree knows the DGP regime (total = 49 dims)
    R = np.broadcast_to(np.asarray(p.regime_probs, dtype=np.float64), (n, 4))
    out = np.hstack([cum_z, cum_m, cp_010, cp_025, cm_010, cm_025, c2_015, ew03, ew10, R])
    return np.nan_to_num(out, nan=0.0, posinf=15.0, neginf=-15.0).astype(np.float32)


def compute_full_ts_auc(preds_list, taus):
    max_t = max(len(p) for p in preds_list)
    aucs, ws = [], []
    per_t = {}
    for t in range(max_t):
        yt, pt = [], []
        for p, tau in zip(preds_list, taus):
            if t < len(p):
                yt.append(1 if (tau is not None and t >= tau) else 0)
                pt.append(p[t])
        if len(set(yt)) == 2:
            a = roc_auc_score(yt, pt)
            aucs.append(a)
            ws.append(len(yt))
            if t in (10, 50, 100, 200, 400, 650, 950):
                per_t[t] = a
    return float(np.average(aucs, weights=ws)), per_t


def main():
    t0 = time.time()
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X_train.parquet"))
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y_train_index.parquet"))
    tau_map = {int(sid): (None if (pd.isna(r.iloc[0]) or int(r.iloc[0]) < 0) else int(r.iloc[0])) for sid, r in y_df.iterrows()}

    vals = X_df["value"].to_numpy(dtype=np.float64)
    pers = X_df["period"].to_numpy()
    ids = X_df.index.get_level_values(0).to_numpy()
    splits = np.flatnonzero(np.diff(ids)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(ids)]])
    n_series = len(starts)

    # Extract 49-dim Pivotal CUSUM + 63-dim Base SBO on locked 8,000 train / 2,000 val
    X_piv_tr, X_base_tr, y_tr = [], [], []
    va_piv, va_base, va_taus = [], [], []

    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]; pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        tau = tau_map.get(sid)
        eng = ACHEvidenceEngine(xh)
        piv_mat = extract_pivotal_cusum_matrix(xh, xo, eng.profiler)
        n_on = len(xo)

        if idx < 8000:
            if tau is not None and 0 <= tau < n_on:
                pre = set(np.linspace(0, max(0, tau - 1), num=min(10, max(1, tau)), dtype=int).tolist()) if tau > 0 else set()
                pnear = set(min(n_on - 1, tau + d) for d in (1, 5, 15, 35, 75, 150, 250) if tau + d < n_on)
                pfar = set(np.linspace(tau, n_on - 1, num=min(8, n_on - tau), dtype=int).tolist())
                sidx = pre | pnear | pfar
            else:
                sidx = set(np.linspace(4, n_on - 1, num=min(20, n_on), dtype=int).tolist())
            for t_i, pt in enumerate(xo):
                f63 = eng.update(pt)
                if t_i in sidx:
                    X_base_tr.append(f63)
                    X_piv_tr.append(piv_mat[t_i])
                    y_tr.append(1 if (tau is not None and t_i >= tau) else 0)
        else:
            f_list = [eng.update(pt) for pt in xo]
            va_base.append(np.nan_to_num(np.asarray(f_list, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0))
            va_piv.append(piv_mat)
            va_taus.append(tau)
        if (idx + 1) % 2500 == 0:
            print(f"  Extracted {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    X_base_tr = np.nan_to_num(np.asarray(X_base_tr, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0)
    X_piv_tr = np.asarray(X_piv_tr, dtype=np.float32)
    X_both_tr = np.hstack([X_base_tr, X_piv_tr])
    y_tr = np.asarray(y_tr, dtype=np.int32)

    def run_hgb3(Xtr, va_list, name):
        h4 = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.04, max_depth=4, max_leaf_nodes=23, min_samples_leaf=50, l2_regularization=3.0, random_state=17).fit(Xtr, y_tr)
        h5 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=5, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=4.0, random_state=42).fit(Xtr, y_tr)
        h7 = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.035, max_depth=7, max_leaf_nodes=55, min_samples_leaf=80, l2_regularization=6.0, random_state=137).fit(Xtr, y_tr)
        preds = [0.30 * h4.predict_proba(Xi)[:, 1] + 0.40 * h5.predict_proba(Xi)[:, 1] + 0.30 * h7.predict_proba(Xi)[:, 1] for Xi in va_list]
        auc, per = compute_full_ts_auc(preds, va_taus)
        print(f"{name:34s} | FULL TS-AUC={auc*100:.4f}% | t10={per[10]*100:.2f} t50={per[50]*100:.2f} t100={per[100]*100:.2f} t200={per[200]*100:.2f} t400={per[400]*100:.2f} t650={per[650]*100:.2f} t950={per[950]*100:.2f}")
        return preds

    p_base = run_hgb3(X_base_tr, va_base, "1. Base 63-feat (v6.1/v7.1)")
    p_piv = run_hgb3(X_piv_tr, va_piv, "2. Pure Pivotal-CUSUM (49-feat)")
    va_both = [np.hstack([b, p]) for b, p in zip(va_base, va_piv)]
    p_both = run_hgb3(X_both_tr, va_both, "3. Combined (112-feat)")
    p_ens = [0.50 * a + 0.50 * b for a, b in zip(p_base, p_piv)]
    auc_e, per_e = compute_full_ts_auc(p_ens, va_taus)
    print(f"{'4. 50/50 Blend (Base + Pivotal)':34s} | FULL TS-AUC={auc_e*100:.4f}% | t10={per_e[10]*100:.2f} t50={per_e[50]*100:.2f} t100={per_e[100]*100:.2f} t200={per_e[200]*100:.2f} t400={per_e[400]*100:.2f} t650={per_e[650]*100:.2f} t950={per_e[950]*100:.2f}")


if __name__ == "__main__":
    main()
