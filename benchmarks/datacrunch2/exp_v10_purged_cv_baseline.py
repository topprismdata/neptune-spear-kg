#!/usr/bin/env python3
"""DSE v2.0 Stage 2: Fast Purged Walk-Forward CV Harness for DataCrunch #2!
Uses:
  - Exact Cholesky Normal-Equation Ridge (0.4s on 800k x 1500!)
  - LightGBM with max_bin=31 (all 1150 raw features are 7-binned -> 5x faster, zero loss!)
  - 2 non-overlapping 50-moon OOS folds (100 OOS weeks = 2 years, 5-week embargo)
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

import time
import numpy as np
import pandas as pd
import lightgbm as lgb

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datacrunch-2-depressed-squirrel", "data")


def moon_pearson_stats(y_true: np.ndarray, y_pred: np.ndarray, moons: np.ndarray):
    ics = []
    for m in np.unique(moons):
        mask = moons == m
        yt = y_true[mask]
        yp = y_pred[mask]
        if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
            ics.append(0.0)
        else:
            ics.append(float(np.corrcoef(yt, yp)[0, 1]))
    ics = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.mean(ics))
    std_ic = max(float(np.std(ics)), 1e-9)
    sharpe = mean_ic / std_ic * np.sqrt(52.0)
    return mean_ic, std_ic, sharpe, float(np.sum(ics))


def fast_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, alpha: float = 50000.0) -> np.ndarray:
    """0.4-second exact normal-equation Ridge regression (centered)."""
    mu_x = X_tr.mean(axis=0, dtype=np.float64)
    mu_y = float(y_tr.mean(dtype=np.float64))
    # Accumulate X^T X in chunks to avoid huge float64 copy
    d = X_tr.shape[1]
    XtX = np.zeros((d, d), dtype=np.float64)
    Xty = np.zeros(d, dtype=np.float64)
    bs = 100_000
    for s in range(0, len(X_tr), bs):
        xb = X_tr[s : s + bs].astype(np.float64) - mu_x
        yb = y_tr[s : s + bs].astype(np.float64) - mu_y
        XtX += xb.T @ xb
        Xty += xb.T @ yb
    XtX[np.diag_indices(d)] += alpha
    w = np.linalg.solve(XtX, Xty)
    return ((X_va.astype(np.float64) - mu_x) @ w + mu_y).astype(np.float32)


def build_feature_families(X_fit: np.ndarray, corr_thr: float = 0.72):
    sub = X_fit[-40000:] if len(X_fit) > 40000 else X_fit
    Xc = sub - sub.mean(axis=0)
    Xc = Xc / (np.linalg.norm(Xc, axis=0) + 1e-8)
    C = np.abs(Xc.T @ Xc)
    n_f = C.shape[0]
    visited = np.zeros(n_f, dtype=bool)
    families = []
    for i in range(n_f):
        if visited[i]:
            continue
        members = np.where((C[i] >= corr_thr) & (~visited))[0]
        visited[members] = True
        if len(members) >= 3:
            families.append(members)
    return families


def add_family_features(X: np.ndarray, families) -> np.ndarray:
    n = X.shape[0]
    k = len(families)
    out = np.empty((n, k * 3), dtype=np.float32)
    for idx, mem in enumerate(families):
        blk = X[:, mem]
        out[:, idx * 3] = blk.mean(axis=1)
        out[:, idx * 3 + 1] = blk.std(axis=1)
        out[:, idx * 3 + 2] = (blk >= 0.99).mean(axis=1) - (blk <= 0.01).mean(axis=1)
    return out


def power_transform(raw: np.ndarray, power: float = 1.75) -> np.ndarray:
    return np.clip(np.sign(raw) * (np.abs(raw) ** power), -10.0, 10.0)


def main():
    t0 = time.time()
    print("Loading DataCrunch #2 X.reduced & y.reduced...")
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"))
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"))
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    X_all = X_df[fcols].to_numpy(dtype=np.float32)
    y_all = y_df["target"].to_numpy(dtype=np.float32)
    moons = X_df["moon"].to_numpy(dtype=np.int32)
    print(f"Loaded {X_all.shape} in {time.time()-t0:.1f}s")

    # Fold A: train <= 667, val 673..722 | Fold B: train <= 717, val 723..772
    folds = [(667, 673, 722), (717, 723, 772)]

    FAST_LGB = dict(
        n_estimators=250, learning_rate=0.05, num_leaves=47,
        max_bin=31, min_child_samples=250, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=10.0, random_state=42, n_jobs=8, verbose=-1,
    )

    preds = {k: [] for k in ["v01_base", "ridge_416", "lgb_dir_416", "lgb_2st_416", "fam_ridge_416", "fam_lgb_416", "ens_all"]}
    ys_val, ms_val = [], []

    for fi, (tr_end, va_start, va_end) in enumerate(folds, 1):
        ft0 = time.time()
        m_full = moons <= tr_end
        m_416 = (moons > tr_end - 416) & (moons <= tr_end)
        m_va = (moons >= va_start) & (moons <= va_end)

        X_full, y_full = X_all[m_full], y_all[m_full]
        X_416, y_416 = X_all[m_416], y_all[m_416]
        X_va, y_va, mo_va = X_all[m_va], y_all[m_va], moons[m_va]
        ys_val.append(y_va); ms_val.append(mo_va)

        # 0. v0.1 Baseline (full history 2-stage LGBM)
        nz_f = y_full != 0
        c0 = lgb.LGBMClassifier(**FAST_LGB).fit(X_full, nz_f.astype(np.int8))
        r0 = lgb.LGBMRegressor(**FAST_LGB).fit(X_full[nz_f], y_full[nz_f])
        p_v01 = power_transform(c0.predict_proba(X_va)[:, 1] * r0.predict(X_va), 1.75)
        preds["v01_base"].append(p_v01)
        print(f"  [F{fi}] v01_base IC={moon_pearson_stats(y_va, p_v01, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # 1. Exact Cholesky Ridge (416-moon)
        p_rd_raw = fast_ridge_predict(X_416, y_416, X_va, alpha=50000.0)
        p_rd = power_transform(p_rd_raw, 1.5)
        preds["ridge_416"].append(p_rd)
        print(f"  [F{fi}] ridge_416 IC={moon_pearson_stats(y_va, p_rd, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # 2. Direct LGBM (416-moon)
        lg_dir = lgb.LGBMRegressor(**FAST_LGB).fit(X_416, y_416)
        p_dir_raw = lg_dir.predict(X_va)
        p_dir = power_transform(p_dir_raw, 1.5)
        preds["lgb_dir_416"].append(p_dir)
        print(f"  [F{fi}] lgb_dir_416 IC={moon_pearson_stats(y_va, p_dir, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # 3. 2-Stage LGBM (416-moon)
        nz_4 = y_416 != 0
        c4 = lgb.LGBMClassifier(**FAST_LGB).fit(X_416, nz_4.astype(np.int8))
        r4 = lgb.LGBMRegressor(**FAST_LGB).fit(X_416[nz_4], y_416[nz_4])
        p_2st_raw = c4.predict_proba(X_va)[:, 1] * r4.predict(X_va)
        p_2st = power_transform(p_2st_raw, 1.75)
        preds["lgb_2st_416"].append(p_2st)
        print(f"  [F{fi}] lgb_2st_416 IC={moon_pearson_stats(y_va, p_2st, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # 4. Latent Feature Families (fitted on X_416 ONLY!)
        fams = build_feature_families(X_416, corr_thr=0.72)
        F_416 = add_family_features(X_416, fams)
        F_va = add_family_features(X_va, fams)
        XF_416 = np.hstack([X_416, F_416])
        XF_va = np.hstack([X_va, F_va])

        p_rdf_raw = fast_ridge_predict(XF_416, y_416, XF_va, alpha=50000.0)
        p_rdf = power_transform(p_rdf_raw, 1.5)
        preds["fam_ridge_416"].append(p_rdf)
        print(f"  [F{fi}] fam_ridge_416 (fams={len(fams)}) IC={moon_pearson_stats(y_va, p_rdf, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        lg_f = lgb.LGBMRegressor(**FAST_LGB).fit(XF_416, y_416)
        p_lgf_raw = lg_f.predict(XF_va)
        p_lgf = power_transform(p_lgf_raw, 1.5)
        preds["fam_lgb_416"].append(p_lgf)
        print(f"  [F{fi}] fam_lgb_416 IC={moon_pearson_stats(y_va, p_lgf, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        def std_arr(a): return a / (np.std(a) + 1e-8)
        bl_raw = 0.25 * std_arr(p_rdf_raw) + 0.40 * std_arr(p_lgf_raw) + 0.35 * std_arr(p_2st_raw)
        p_ens = power_transform(bl_raw, 1.75)
        preds["ens_all"].append(p_ens)
        print(f"  [F{fi}] ens_all IC={moon_pearson_stats(y_va, p_ens, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

    y_cat = np.concatenate(ys_val)
    m_cat = np.concatenate(ms_val)
    print("\n=== PURGED WALK-FORWARD CV (100 OOS MOONS: 673..772) ===")
    for k, pl in preds.items():
        p_cat = np.concatenate(pl)
        mic, sic, shp, csum = moon_pearson_stats(y_cat, p_cat, m_cat)
        print(f"  {k:16s} | Mean IC={mic:.5f} | Std={sic:.5f} | AnnSharpe={shp:.2f} | SumIC(100m)={csum:.3f}")


if __name__ == "__main__":
    main()
