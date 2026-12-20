#!/usr/bin/env python3
"""Controlled Experiment D (DSE v7.1-Fa):
Test adding 4 O(1) Orthogonal Physics Channels to sbo_engine (63 -> 67 features):
  1-2. Causal GARCH(1,1) Standardized Innovation (cum_log_zg2, ew_zg2)
  3-4. Exact O(1) Sherman-Morrison RLS AR(4) Chow Parameter Drift (chow_mahal, chow_l2)
on the locked 8,000-train / 2,000-val official holdout (exact full-horizon TS-AUC).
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
from sbo_engine import ACHEvidenceEngine

DATA_DIR = os.path.join(LIVE_DIR, "data")


class GarchAndRLSStream:
    """Pure O(1)-per-step Causal GARCH(1,1) Whitener + Sherman-Morrison RLS AR(4) Chow Drift."""

    def __init__(self, xh: np.ndarray, prof):
        nh = len(xh)
        # Fit historical AR(12) residuals for GARCH(1,1) calibration
        if nh > 20:
            Xh12 = np.column_stack([np.ones(nh - 12)] + [xh[11 - k : nh - 1 - k] for k in range(12)])
            uh = np.clip((xh[12:] - Xh12 @ prof.w12) / prof.sd_e12, -8.0, 8.0)
            u2h = uh * uh
            c1 = float(np.corrcoef(u2h[:-1], u2h[1:])[0, 1]) if np.std(u2h) > 1e-6 else 0.0
            a1 = max(0.0, min(0.85, c1 if np.isfinite(c1) else 0.0))
        else:
            uh = np.zeros(1)
            a1 = 0.0

        self.alpha_g = min(0.25, max(0.02, 0.30 * a1))
        self.beta_g = min(0.92, max(0.0, 0.85 * a1))
        if self.alpha_g + self.beta_g >= 0.96:
            sc = 0.96 / (self.alpha_g + self.beta_g)
            self.alpha_g *= sc
            self.beta_g *= sc
        self.omega_g = max(0.02, 1.0 - self.alpha_g - self.beta_g)

        sig2 = 1.0
        for u_val in uh[-100:]:
            sig2 = self.omega_g + self.alpha_g * (u_val * u_val) + self.beta_g * sig2
        self.sig2 = sig2
        self.sum_lzg2 = 0.0
        self.ew_zg2 = 1.0
        self.t = 0

        # Initialize O(1) Sherman-Morrison RLS AR(4) from historical AR(4)
        if nh > 10:
            Xh4 = np.column_stack([np.ones(nh - 4)] + [xh[3 - k : nh - 1 - k] for k in range(4)])
            yh4 = xh[4:]
            G_h = Xh4.T @ Xh4 + 1e-2 * np.eye(5)
            self.w0 = np.linalg.solve(G_h, Xh4.T @ yh4)
        else:
            self.w0 = np.zeros(5, dtype=np.float64)
        self.w = self.w0.copy()
        self.P = np.eye(5, dtype=np.float64) * 0.5  # initial RLS covariance
        self.lam = 0.985
        self.inv_lam = 1.0 / self.lam
        self.sd2 = max(prof.sd_e12 * prof.sd_e12, 1e-4)
        # Keep last 4 raw x values
        tail4 = xh[-4:] if nh >= 4 else np.pad(xh, (4 - nh, 0), constant_values=prof.mu_h)
        self.x1, self.x2, self.x3, self.x4 = float(tail4[-1]), float(tail4[-2]), float(tail4[-3]), float(tail4[-4])
        self.max_chow = 0.0

    def update(self, x_val: float, u12: float):
        self.t += 1
        # 1. Causal GARCH(1,1) standardized innovation
        zg2 = (u12 * u12) / max(self.sig2, 1e-4)
        zg2 = min(zg2, 64.0)
        self.sig2 = self.omega_g + self.alpha_g * (u12 * u12) + self.beta_g * self.sig2
        self.sum_lzg2 += math.log(zg2 + 1e-2)
        self.ew_zg2 = 0.96 * self.ew_zg2 + 0.04 * zg2
        cum_lzg2 = self.sum_lzg2 / float(self.t)
        log_ew_zg2 = math.log(self.ew_zg2 + 1e-2)

        # 2. Exact O(1) Sherman-Morrison RLS AR(4) update
        phi = np.array([1.0, self.x1, self.x2, self.x3, self.x4], dtype=np.float64)
        np.clip(phi, -8.0, 8.0, out=phi)
        Pphi = self.P @ phi
        denom = self.lam + float(phi @ Pphi)
        K = Pphi / max(denom, 1e-6)
        err = max(-10.0, min(10.0, x_val - float(phi @ self.w)))
        self.w += K * err
        self.P = (self.P - np.outer(K, Pphi)) * self.inv_lam

        dw = self.w - self.w0
        chow_l2 = float(np.dot(dw, dw))
        # Normalized parameter drift weighted by precision
        chow_log = math.log1p(chow_l2 / self.sd2)
        if chow_log > self.max_chow:
            self.max_chow = chow_log

        self.x4, self.x3, self.x2, self.x1 = self.x3, self.x2, self.x1, x_val
        return (cum_lzg2, log_ew_zg2, chow_log, self.max_chow)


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

    X_tr_67, y_tr = [], []
    va_67, va_taus = [], []

    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]; pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        tau = tau_map.get(sid)
        eng = ACHEvidenceEngine(xh)
        gr = GarchAndRLSStream(xh, eng.profiler)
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
                f4 = gr.update(pt, float(eng.last_v7_micro[3]))
                if t_i in sidx:
                    X_tr_67.append(f63 + f4)
                    y_tr.append(1 if (tau is not None and t_i >= tau) else 0)
        else:
            f_list = []
            for pt in xo:
                f63 = eng.update(pt)
                f4 = gr.update(pt, float(eng.last_v7_micro[3]))
                f_list.append(f63 + f4)
            va_67.append(np.nan_to_num(np.asarray(f_list, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0))
            va_taus.append(tau)
        if (idx + 1) % 2500 == 0:
            print(f"  Extracted {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    X_tr_67 = np.nan_to_num(np.asarray(X_tr_67, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0)
    y_tr = np.asarray(y_tr, dtype=np.int32)

    for name, cols in [
        ("Base 63-feat (HGB-3d)", list(range(63))),
        ("+2 Causal GARCH(1,1) (65-feat)", list(range(63)) + [63, 64]),
        ("+2 RLS Chow AR4 Drift (65-feat)", list(range(63)) + [65, 66]),
        ("+4 GARCH+RLS Chow (67-feat)", list(range(67))),
    ]:
        h4 = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.04, max_depth=4, max_leaf_nodes=23, min_samples_leaf=50, l2_regularization=3.0, random_state=17).fit(X_tr_67[:, cols], y_tr)
        h5 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=5, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=4.0, random_state=42).fit(X_tr_67[:, cols], y_tr)
        h7 = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.035, max_depth=7, max_leaf_nodes=55, min_samples_leaf=80, l2_regularization=6.0, random_state=137).fit(X_tr_67[:, cols], y_tr)
        preds = [0.30 * h4.predict_proba(Xi[:, cols])[:, 1] + 0.40 * h5.predict_proba(Xi[:, cols])[:, 1] + 0.30 * h7.predict_proba(Xi[:, cols])[:, 1] for Xi in va_67]
        auc, per = compute_full_ts_auc(preds, va_taus)
        print(f"{name:34s} | FULL TS-AUC={auc*100:.4f}% | t100={per[100]*100:.2f} t400={per[400]*100:.2f} t950={per[950]*100:.2f}")


if __name__ == "__main__":
    main()
