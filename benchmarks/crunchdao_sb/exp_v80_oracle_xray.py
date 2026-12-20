#!/usr/bin/env python3
"""DSE v8.0 Stage 1: Exact Oracle Ceiling & Feature Importance X-Ray on X_train.parquet!
Compares x_historical vs x_online[tau:] (for break) and vs x_online[mid:] (for no-break)
across 55 Alphabot/2nd-place static features to discover WHICH EXACT SIGNALS we are missing!
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import DGPRegimeProfiler

DATA_DIR = os.path.join(LIVE_DIR, "data")


def extract_oracle_features(xh: np.ndarray, xp: np.ndarray) -> tuple:
    """Extract 44 comprehensive static features comparing xh (before) vs xp (after)."""
    p = DGPRegimeProfiler(xh)
    nh, np_ = len(xh), len(xp)
    mh, sh = float(np.mean(xh)), max(float(np.std(xh)), 1e-8)
    mp, sp = float(np.mean(xp)), max(float(np.std(xp)), 1e-8)

    # 1. Raw standardized moments & robust moments
    d_mean = (mp - mh) / sh
    ad_mean = abs(d_mean)
    log_var = np.log((sp * sp + 1e-8) / (sh * sh + 1e-8))
    alog_var = abs(log_var)
    med_h, med_p = float(np.median(xh)), float(np.median(xp))
    mad_h = max(float(np.median(np.abs(xh - med_h))) * 1.4826, 1e-8)
    mad_p = max(float(np.median(np.abs(xp - med_p))) * 1.4826, 1e-8)
    d_med = abs(med_p - med_h) / mad_h
    log_mad = np.log(mad_p / mad_h)
    alog_mad = abs(log_mad)

    # Quantiles & IQR & Tails
    qh = np.quantile(xh, [0.05, 0.1, 0.25, 0.75, 0.9, 0.95])
    qp = np.quantile(xp, [0.05, 0.1, 0.25, 0.75, 0.9, 0.95])
    iqr_h = max(qh[3] - qh[2], 1e-8)
    iqr_p = max(qp[3] - qp[2], 1e-8)
    log_iqr = np.log(iqr_p / iqr_h)
    tail_h = max(qh[5] - qh[0], 1e-8)
    tail_p = max(qp[5] - qp[0], 1e-8)
    log_tail = np.log(tail_p / tail_h)
    tail_ratio_diff = (tail_p / iqr_p) - (tail_h / iqr_h)

    skew_d = float(stats.skew(xp) - stats.skew(xh))
    kurt_d = float(stats.kurtosis(xp) - stats.kurtosis(xh))

    # 2. Formal 2-sample tests on RAW x
    ks_raw = float(stats.ks_2samp(xh, xp).statistic)
    w1_raw = float(stats.wasserstein_distance(xh, xp)) / sh
    cvm_raw = float(stats.cramervonmises_2samp(xh, xp).statistic)
    try:
        flig_raw = float(np.log1p(stats.fligner(xh, xp).statistic))
    except Exception:
        flig_raw = 0.0
    try:
        lev_raw = float(np.log1p(stats.levene(xh, xp).statistic))
    except Exception:
        lev_raw = 0.0
    try:
        mw_raw = float(abs(stats.mannwhitneyu(xh, xp).statistic / (nh * np_) - 0.5))
    except Exception:
        mw_raw = 0.0
    try:
        mood_raw = float(abs(stats.mood(xh, xp).statistic))
    except Exception:
        mood_raw = 0.0

    # 3. First & second difference variance + abs-value mean/var
    dxh, dxp = np.diff(xh), np.diff(xp)
    d2xh, d2xp = np.diff(dxh), np.diff(dxp)
    log_dvar = np.log((np.var(dxp) + 1e-8) / (np.var(dxh) + 1e-8))
    log_d2var = np.log((np.var(d2xp) + 1e-8) / (np.var(d2xh) + 1e-8))
    d_abs_mean = (np.mean(np.abs(xp - mh)) - np.mean(np.abs(xh - mh))) / sh
    d_abs_dmean = (np.mean(np.abs(dxp)) - np.mean(np.abs(dxh))) / (np.std(dxh) + 1e-8)

    # 4. Autocorrelation shifts (lags 1, 2, 3, 5 + abs-x lag 1, 2)
    def acf(a, k):
        if len(a) <= k + 2 or np.std(a) < 1e-8: return 0.0
        return float(np.corrcoef(a[:-k], a[k:])[0, 1])

    d_acf1 = acf(xp, 1) - acf(xh, 1)
    d_acf2 = acf(xp, 2) - acf(xh, 2)
    d_acf3 = acf(xp, 3) - acf(xh, 3)
    d_acf5 = acf(xp, 5) - acf(xh, 5)
    d_aacf1 = acf(np.abs(xp - mh), 1) - acf(np.abs(xh - mh), 1)
    d_aacf2 = acf(np.abs(xp - mh), 2) - acf(np.abs(xh - mh), 2)

    # 5. Spectral / FFT bandpower shifts (4 frequency bands!)
    def fft_bands(a):
        f = np.abs(np.fft.rfft(a - np.mean(a))) ** 2
        f = f / (np.sum(f) + 1e-12)
        L = len(f)
        return [
            float(np.sum(f[1 : max(2, L // 8)])),
            float(np.sum(f[max(2, L // 8) : max(3, L // 4)])),
            float(np.sum(f[max(3, L // 4) : max(4, L // 2)])),
            float(np.sum(f[max(4, L // 2) :])),
            float(-np.sum(f * np.log(f + 1e-12)) / max(1.0, np.log(L))),  # spectral entropy!
        ]

    fb_h = fft_bands(xh)
    fb_p = fft_bands(xp)
    d_fb = [fb_p[i] - fb_h[i] for i in range(5)]

    # 6. AR(12) whitened residuals (our current main weapon!)
    Xh12 = np.column_stack([np.ones(nh - 12)] + [xh[11 - k : nh - 1 - k] for k in range(12)])
    uh = np.clip((xh[12:] - Xh12 @ p.w12) / p.sd_e12, -8, 8)
    tail12 = xh[-12:]
    buf = np.concatenate([tail12, xp])
    X12 = np.column_stack([np.ones(np_)] + [buf[11 - k : 11 + np_ - k] for k in range(12)])
    u12 = np.clip((xp - X12 @ p.w12) / p.sd_e12, -8, 8)
    s_logu2 = float(np.mean(np.log(u12 * u12 + 1e-2)) - p.mu_logu2_h)
    s_uvar = float(np.log(np.var(u12) + 1e-4))
    ks_u = float(stats.ks_2samp(uh, u12).statistic)
    w1_u = float(stats.wasserstein_distance(uh, u12))
    flig_u = float(np.log1p(stats.fligner(uh, u12).statistic))
    mood_u = float(abs(stats.mood(uh, u12).statistic))
    u_acf1 = acf(u12, 1)
    u_aacf1 = acf(np.abs(u12), 1) - acf(np.abs(uh), 1)

    # 7. Sign / threshold crossing rate + linear trend slope!
    zc_raw = float(np.mean((xp[:-1] - mh) * (xp[1:] - mh) < 0) - np.mean((xh[:-1] - mh) * (xh[1:] - mh) < 0))
    slope_p = float(np.polyfit(np.linspace(0, 1, np_), xp, 1)[0]) / sh
    slope_h = float(np.polyfit(np.linspace(0, 1, nh), xh, 1)[0]) / sh
    d_slope = abs(slope_p - slope_h)

    return (
        d_mean, ad_mean, log_var, alog_var, d_med, log_mad, alog_mad,
        log_iqr, log_tail, tail_ratio_diff, skew_d, kurt_d,
        ks_raw, w1_raw, cvm_raw, flig_raw, lev_raw, mw_raw, mood_raw,
        log_dvar, log_d2var, d_abs_mean, d_abs_dmean,
        d_acf1, d_acf2, d_acf3, d_acf5, d_aacf1, d_aacf2,
        d_fb[0], d_fb[1], d_fb[2], d_fb[3], d_fb[4],
        s_logu2, s_uvar, ks_u, w1_u, flig_u, mood_u, u_acf1, u_aacf1,
        zc_raw, d_slope,
    )


NAMES = [
    "d_mean", "ad_mean", "log_var", "alog_var", "d_med", "log_mad", "alog_mad",
    "log_iqr", "log_tail", "tail_ratio_diff", "skew_d", "kurt_d",
    "ks_raw", "w1_raw", "cvm_raw", "flig_raw", "lev_raw", "mw_raw", "mood_raw",
    "log_dvar", "log_d2var", "d_abs_mean", "d_abs_dmean",
    "d_acf1", "d_acf2", "d_acf3", "d_acf5", "d_aacf1", "d_aacf2",
    "fft_b0", "fft_b1", "fft_b2", "fft_b3", "fft_ent",
    "s_logu2", "s_uvar", "ks_u", "w1_u", "flig_u", "mood_u", "u_acf1", "u_aacf1",
    "zc_raw", "d_slope",
]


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

    # Equal-length N=200 oracle test on 5,000 series (4,000 train / 1,000 val)
    X_rows, y_rows = [], []
    for idx in range(5000):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]; pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        tau = tau_map.get(sid)
        if tau is None:
            if len(xo) < 300: continue
            xp = xo[100:300]
            y_rows.append(0)
        else:
            if tau + 200 > len(xo): continue
            xp = xo[tau : tau + 200]
            y_rows.append(1)
        X_rows.append(extract_oracle_features(xh, xp))

    X = np.nan_to_num(np.asarray(X_rows, dtype=np.float64), nan=0.0, posinf=15.0, neginf=-15.0)
    y = np.asarray(y_rows, dtype=np.int32)
    n_tr = int(len(y) * 0.8)
    Xtr, ytr, Xva, yva = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    hgb = HistGradientBoostingClassifier(max_iter=250, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=3.0, random_state=42).fit(Xtr, ytr)
    p = hgb.predict_proba(Xva)[:, 1]
    print(f"=== ORACLE N=200 (tr={len(ytr)}, va={len(yva)}, {time.time()-t0:.1f}s) ===")
    print(f"  Full 44-feat Oracle ROC-AUC = {roc_auc_score(yva, p)*100:.2f}%")

    # Also test ONLY our current AR12-u features (cols 34..41) vs ALL 44 features!
    hgb_u = HistGradientBoostingClassifier(max_iter=250, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=3.0, random_state=42).fit(Xtr[:, 34:42], ytr)
    print(f"  AR12-u-only (8 feat) AUC    = {roc_auc_score(yva, hgb_u.predict_proba(Xva[:, 34:42])[:, 1])*100:.2f}%")

    pi = permutation_importance(hgb, Xva, yva, scoring="roc_auc", n_repeats=5, random_state=42)
    order = np.argsort(pi.importances_mean)[::-1]
    print("\n=== TOP 18 ORACLE FEATURES (Permutation ROC-AUC Importance) ===")
    for k in order[:18]:
        uni = roc_auc_score(yva, Xva[:, k])
        print(f"  {NAMES[k]:16s} | perm_imp={pi.importances_mean[k]*100:+.3f}% | uni_AUC={max(uni,1-uni)*100:.2f}%")


if __name__ == "__main__":
    main()
