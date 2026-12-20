#!/usr/bin/env python3
"""DSE v2.0 Stage 3 (DataCrunch #2 v1.0 Breakthrough):
Test the 4-Pillar Alpha Architecture on the locked 100-week Purged Walk-Forward CV (moons 673..772):
  1. Pillar 1: Feature-Family 2-Stage LightGBM (P(nz) * E[y|nz], 416 moons, max_bin=31)
  2. Pillar 2: Feature-Family 3-Class Tail LightGBM (P(y>0) - P(y<0), 416 moons, max_bin=31)
  3. Pillar 3: Feature-Family 2-Stage Cholesky Ridge (P_ridge(nz) * E_ridge[y|nz], 1s!)
  4. Pillar 4: TabM (Yandex ICLR 2025, K=16 BatchEnsemble MLP) on (1150 + Families)
               trained with EXACT PER-MOON DIFFERENTIABLE PEARSON CORRELATION LOSS!
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def fast_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, alpha: float = 50000.0) -> np.ndarray:
    mu_x = X_tr.mean(axis=0, dtype=np.float64)
    mu_y = float(y_tr.mean(dtype=np.float64))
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


def power_transform(raw: np.ndarray, power: float = 1.75) -> np.ndarray:
    return np.clip(np.sign(raw) * (np.abs(raw) ** power), -10.0, 10.0)


def std_by_moon(pred: np.ndarray, moons: np.ndarray) -> np.ndarray:
    out = np.empty_like(pred, dtype=np.float32)
    for m in np.unique(moons):
        mask = moons == m
        v = pred[mask]
        out[mask] = (v - v.mean()) / (v.std() + 1e-8)
    return out


class BatchEnsembleLinear(nn.Module):
    """Yandex TabM (ICLR 2025) rank-1 BatchEnsemble Linear layer: K diverse sub-models in 1 matmul!"""

    def __init__(self, in_features: int, out_features: int, k: int = 16):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))
        self.r = nn.Parameter(torch.ones(k, in_features))
        self.s = nn.Parameter(torch.ones(k, out_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.normal_(self.r, mean=1.0, std=0.1)
        nn.init.normal_(self.s, mean=1.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_features)
        xr = x * self.r.unsqueeze(0)
        out = F.linear(xr, self.weight)
        return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMPearsonNet(nn.Module):
    """TabM (K=16 BatchEnsemble MLP) with Direct Per-Moon Pearson IC Optimization."""

    def __init__(self, in_dim: int, hidden: int = 256, k: int = 16, dropout: float = 0.25):
        super().__init__()
        self.k = k
        self.l1 = BatchEnsembleLinear(in_dim, hidden, k=k)
        self.ln1 = nn.LayerNorm(hidden)
        self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.ln2 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = BatchEnsembleLinear(hidden // 2, 1, k=k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim) -> expand to (B, K, in_dim)
        h = x.unsqueeze(1).expand(-1, self.k, -1)
        h = self.drop(F.silu(self.ln1(self.l1(h))))
        h = self.drop(F.silu(self.ln2(self.l2(h))))
        return self.head(h).squeeze(-1)  # (B, K)


def train_tabm_pearson(X_tr: np.ndarray, y_tr: np.ndarray, m_tr: np.ndarray, X_va: np.ndarray, epochs: int = 14, seed: int = 42):
    """Train TabM (K=16) with EXACT Per-Moon Differentiable Pearson Correlation Loss!"""
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    # Standardize features cleanly on train
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=0, dtype=np.float64).astype(np.float32), 1e-4)

    # Group indices by moon (1 moon ~ 2,000 stocks = 1 exact cross-sectional batch!)
    uniq_m = np.unique(m_tr)
    moon_slices = []
    for m in uniq_m:
        idx = np.flatnonzero(m_tr == m)
        if len(idx) >= 100:
            moon_slices.append(idx)

    model = TabMPearsonNet(in_dim=X_tr.shape[1], hidden=256, k=16, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(moon_slices))
        for mi in order:
            idx = moon_slices[mi]
            xb = torch.from_numpy((X_tr[idx] - mu) / sd)
            yb = torch.from_numpy(y_tr[idx])  # (N,)
            preds = model(xb)  # (N, K)

            # Exact Per-Moon Differentiable Pearson Loss across all K=16 heads simultaneously!
            yc = yb - yb.mean()
            yn = yc.norm().clamp_min(1e-6)
            pc = preds - preds.mean(dim=0, keepdim=True)
            pn = pc.norm(dim=0).clamp_min(1e-6)
            corrs = (pc * yc.unsqueeze(1)).sum(dim=0) / (pn * yn)  # (K,)
            loss = -corrs.mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    out = np.empty(len(X_va), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X_va), 8192):
            xb = torch.from_numpy((X_va[s : s + 8192] - mu) / sd)
            # Average K=16 heads (each head already learned optimal tail amplification for Pearson IC!)
            out[s : s + 8192] = model(xb).mean(dim=1).numpy()
    return out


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

    folds = [(667, 673, 722), (717, 723, 772)]
    FAST_LGB = dict(
        n_estimators=280, learning_rate=0.05, num_leaves=47,
        max_bin=31, min_child_samples=250, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=10.0, random_state=42, n_jobs=8, verbose=-1,
    )

    keys = ["fam_2st_ridge", "fam_2st_lgb", "fam_3cls_lgb", "fam_tabm", "ens_no_tabm", "ens_4pillar_raw", "ens_4pillar_p15"]
    preds = {k: [] for k in keys}
    ys_val, ms_val = [], []

    for fi, (tr_end, va_start, va_end) in enumerate(folds, 1):
        ft0 = time.time()
        m_416 = (moons > tr_end - 416) & (moons <= tr_end)
        m_va = (moons >= va_start) & (moons <= va_end)

        X_416, y_416, mo_416 = X_all[m_416], y_all[m_416], moons[m_416]
        X_va, y_va, mo_va = X_all[m_va], y_all[m_va], moons[m_va]
        ys_val.append(y_va); ms_val.append(mo_va)

        # Build latent correlation feature families on train ONLY
        fams = build_feature_families(X_416, corr_thr=0.72)
        XF_416 = np.hstack([X_416, add_family_features(X_416, fams)])
        XF_va = np.hstack([X_va, add_family_features(X_va, fams)])
        nz = y_416 != 0

        # Pillar 3: Feature-Family 2-Stage Ridge (1s!)
        p_nz_rd = np.clip(fast_ridge_predict(XF_416, nz.astype(np.float32), XF_va, alpha=50000.0), 0.0, 1.0)
        p_eg_rd = fast_ridge_predict(XF_416[nz], y_416[nz], XF_va, alpha=10000.0)
        p_2st_rd = power_transform(p_nz_rd * p_eg_rd, 1.75)
        preds["fam_2st_ridge"].append(p_2st_rd)
        print(f"  [F{fi}] fam_2st_ridge  IC={moon_pearson_stats(y_va, p_2st_rd, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # Pillar 1: Feature-Family 2-Stage LightGBM
        c4 = lgb.LGBMClassifier(**FAST_LGB).fit(XF_416, nz.astype(np.int8))
        r4 = lgb.LGBMRegressor(**FAST_LGB).fit(XF_416[nz], y_416[nz])
        raw_2st = c4.predict_proba(XF_va)[:, 1] * r4.predict(XF_va)
        p_2st_lgb = power_transform(raw_2st, 1.75)
        preds["fam_2st_lgb"].append(p_2st_lgb)
        print(f"  [F{fi}] fam_2st_lgb    IC={moon_pearson_stats(y_va, p_2st_lgb, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # Pillar 2: Feature-Family 3-Class Tail LightGBM (0: y<0, 1: y==0, 2: y>0)
        y_3cls = np.where(y_416 < 0, 0, np.where(y_416 > 0, 2, 1)).astype(np.int8)
        m3 = lgb.LGBMClassifier(objective="multiclass", num_class=3, **FAST_LGB).fit(XF_416, y_3cls)
        pr3 = m3.predict_proba(XF_va)
        raw_3cls = pr3[:, 2] - pr3[:, 0]
        p_3cls = power_transform(raw_3cls, 1.75)
        preds["fam_3cls_lgb"].append(p_3cls)
        print(f"  [F{fi}] fam_3cls_lgb   IC={moon_pearson_stats(y_va, p_3cls, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # Pillar 4: TabM (K=16 BatchEnsemble MLP, Direct Per-Moon Differentiable Pearson Loss!)
        p_tabm = train_tabm_pearson(XF_416, y_416, mo_416, XF_va, epochs=14, seed=42)
        preds["fam_tabm"].append(p_tabm)
        print(f"  [F{fi}] fam_tabm(K=16) IC={moon_pearson_stats(y_va, p_tabm, mo_va)[0]:.5f} ({time.time()-ft0:.1f}s)")

        # Cross-Paradigm Standardized Ensembles (per-moon Z-score!)
        s_rd = std_by_moon(p_2st_rd, mo_va)
        s_2s = std_by_moon(p_2st_lgb, mo_va)
        s_3c = std_by_moon(p_3cls, mo_va)
        s_tm = std_by_moon(p_tabm, mo_va)

        p_notm = 0.20 * s_rd + 0.45 * s_2s + 0.35 * s_3c
        p_4raw = 0.15 * s_rd + 0.30 * s_2s + 0.25 * s_3c + 0.30 * s_tm
        p_4p15 = power_transform(p_4raw, 1.35)

        preds["ens_no_tabm"].append(p_notm)
        preds["ens_4pillar_raw"].append(p_4raw)
        preds["ens_4pillar_p15"].append(p_4p15)
        print(f"  [F{fi}] ens_4pillar    IC={moon_pearson_stats(y_va, p_4raw, mo_va)[0]:.5f} | p1.35={moon_pearson_stats(y_va, p_4p15, mo_va)[0]:.5f}")

    y_cat = np.concatenate(ys_val)
    m_cat = np.concatenate(ms_val)
    print("\n=== DATACRUNCH #2 v1.0 PURGED WALK-FORWARD CV (100 OOS MOONS: 673..772) ===")
    print("  (Reference v0.1 baseline = 0.04800 | AnnSharpe = 7.89)")
    for k in keys:
        p_cat = np.concatenate(preds[k])
        mic, sic, shp, csum = moon_pearson_stats(y_cat, p_cat, m_cat)
        print(f"  {k:18s} | Mean IC={mic:.5f} | Std={sic:.5f} | AnnSharpe={shp:.2f} | SumIC={csum:.3f}")


if __name__ == "__main__":
    main()
