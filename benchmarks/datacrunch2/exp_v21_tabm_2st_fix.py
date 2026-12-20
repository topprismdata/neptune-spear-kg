#!/usr/bin/env python3
"""DSE v2.0 Controlled Fix (exp_v21):
Root-cause fix for TabM collapse (0.0104 -> 0.0054):
  - Problem: Unregularized Per-Moon Pearson loss on 2300 collinear dims memorized noise by Epoch 2!
  - Fix:
      (A) Clean 2-Stage TabM (BCE for P(nz) + MSE(y|nz) ONLY, NO noisy Pearson loss!)
      (B) Proper TabM regularization: Feature Dropout + Hidden Dropout=0.45 + weight_decay=0.05 + lr=5e-4
      (C) Compare standard TabM (1150 raw) vs U-Shape TabM (2300) vs U-Shape 2-St Ridge (0.03959)
      (D) Also test Feature-Family compression + 2-Stage LightGBM on the exact same 50 OOS moons (723..772)!
"""
import os, time, gc
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datacrunch-2-depressed-squirrel", "data")

def moon_ics(y_true, y_pred, moons):
    ics = []
    for m in np.unique(moons):
        mk = moons == m
        yt, yp = y_true[mk], y_pred[mk]
        ics.append(0.0 if (np.std(yt) < 1e-12 or np.std(yp) < 1e-12) else float(np.corrcoef(yt, yp)[0, 1]))
    return np.asarray(ics, dtype=np.float64)

def pw(a, p=1.5):
    return np.sign(a) * (np.abs(a) ** p)

class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f, out_f, k=16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(k, out_f))
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.normal_(self.r, 1.0, 0.15)
        nn.init.normal_(self.s, 1.0, 0.15)
    def forward(self, x):
        return F.linear(x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

class CleanTabM(nn.Module):
    """Properly regularized ICLR 2025 TabM (K=16) for high-collinearity 7-bin equity features."""
    def __init__(self, in_d, hidden=192, k=16, p_in=0.25, p_h=0.45):
        super().__init__()
        self.k = k
        self.in_drop = nn.Dropout(p_in)
        self.l1 = nn.Linear(in_d, hidden)
        self.s1 = nn.Parameter(torch.ones(k, hidden))
        self.b1 = nn.Parameter(torch.zeros(k, hidden))
        nn.init.normal_(self.s1, 1.0, 0.15)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop1 = nn.Dropout(p_h)
        self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.ln2 = nn.LayerNorm(hidden // 2)
        self.drop2 = nn.Dropout(p_h)
        self.head = BatchEnsembleLinear(hidden // 2, 1, k=k)
    def forward(self, x):
        h = self.l1(self.in_drop(x)).unsqueeze(1) * self.s1.unsqueeze(0) + self.b1.unsqueeze(0)
        h = self.drop1(F.silu(self.ln1(h)))
        h = self.drop2(F.silu(self.ln2(self.l2(h))))
        return self.head(h).squeeze(-1)  # (B, K)

def train_tabm_2stage(X_all, y_all, ix_tr, ix_va, ushape=True, epochs=10, bs=2048, lr=6e-4, wd=0.05):
    torch.set_num_threads(8)
    nz_all = (y_all != 0).astype(np.float32)
    ix_nz = ix_tr[y_all[ix_tr] != 0]

    def xf(t):
        xc = (t - 0.5) * 2.0
        return torch.cat([xc, xc * xc - 0.45], dim=-1) if ushape else xc

    in_d = X_all.shape[1] * (2 if ushape else 1)

    # Stage 1: TabM P(y != 0) with exact BCE loss (per-head!)
    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    m_nz = CleanTabM(in_d, hidden=192, k=16, p_in=0.25, p_h=0.45)
    opt1 = torch.optim.AdamW(m_nz.parameters(), lr=lr, weight_decay=wd)
    sh1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, epochs))
    for ep in range(epochs):
        m_nz.train()
        perm = rng.permutation(ix_tr)
        for s in range(0, len(perm), bs):
            b = perm[s:s+bs]
            xb = xf(torch.from_numpy(X_all[b]))
            yb = torch.from_numpy(nz_all[b]).unsqueeze(1).expand(-1, 16)
            loss = F.binary_cross_entropy_with_logits(m_nz(xb), yb)
            opt1.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m_nz.parameters(), 2.0); opt1.step()
        sh1.step()
    m_nz.eval()
    p_nz = np.empty(len(ix_va), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(ix_va), 8192):
            b = ix_va[s:s+8192]
            p_tm = torch.sigmoid(m_nz(xf(torch.from_numpy(X_all[b])))).mean(dim=1).numpy()
            p_nz[s:s+8192] = p_tm

    # Stage 2: TabM E[y | y != 0] with exact MSE loss (per-head!) on NON-ZERO rows ONLY!
    torch.manual_seed(137)
    rng = np.random.RandomState(137)
    m_dr = CleanTabM(X_all.shape[1], hidden=160, k=16, p_in=0.30, p_h=0.50)
    opt2 = torch.optim.AdamW(m_dr.parameters(), lr=lr, weight_decay=0.08)
    sh2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs * 2))
    for ep in range(epochs * 2):
        m_dr.train()
        perm = rng.permutation(ix_nz)
        for s in range(0, len(perm), 1024):
            b = perm[s:s+1024]
            xb = (torch.from_numpy(X_all[b]) - 0.5) * 2.0
            yb = torch.from_numpy(y_all[b]).unsqueeze(1).expand(-1, 16)
            # Per-head MSE (TabM ICLR 2025 key rule: do NOT average heads before loss!)
            loss = F.mse_loss(m_dr(xb), yb)
            opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m_dr.parameters(), 2.0); opt2.step()
        sh2.step()
    m_dr.eval()
    e_dr = np.empty(len(ix_va), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(ix_va), 8192):
            b = ix_va[s:s+8192]
            xb = (torch.from_numpy(X_all[b]) - 0.5) * 2.0
            e_dr[s:s+8192] = m_dr(xb).mean(dim=1).numpy()
    return p_nz, e_dr

def main():
    t0 = time.time()
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"), filters=[("moon", ">=", 473)])
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"), filters=[("moon", ">=", 473)])
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    moons = X_df["moon"].to_numpy(dtype=np.int32)
    y_all = y_df["target"].to_numpy(dtype=np.float32)
    X_all = X_df[fcols].to_numpy(dtype=np.float32)
    del X_df, y_df; gc.collect()

    ix_tr = np.flatnonzero(moons <= 717)
    ix_va = np.flatnonzero((moons >= 723) & (moons <= 772))
    y_va, m_va = y_all[ix_va], moons[ix_va]
    nz_va = (y_va != 0).astype(int)

    # 1. U-Shape 2-Stage Ridge (reference = 0.03959)
    def fit_rd(y, ix, alpha, sq=False):
        d = X_all.shape[1] * (2 if sq else 1)
        XtX = np.zeros((d, d), dtype=np.float64); Xty = np.zeros(d, dtype=np.float64)
        sx = np.zeros(d, dtype=np.float64); sy = 0.0
        for s in range(0, len(ix), 50000):
            b = ix[s:s+50000]; xc = (X_all[b] - 0.5) * 2.0
            xb = np.hstack([xc, xc * xc]) if sq else xc
            sx += xb.sum(axis=0, dtype=np.float64); sy += float(y[b].sum(dtype=np.float64))
        mux = sx / len(ix); muy = sy / len(ix)
        for s in range(0, len(ix), 50000):
            b = ix[s:s+50000]; xc = (X_all[b] - 0.5) * 2.0
            xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
            XtX += xb.T @ xb; Xty += xb.T @ (y[b].astype(np.float64) - muy)
        XtX[np.diag_indices(d)] += alpha
        return mux, muy, np.linalg.solve(XtX, Xty)
    def pred_rd(mux, muy, w, sq=False):
        xc = (X_all[ix_va] - 0.5) * 2.0
        xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
        return (xb @ w + muy).astype(np.float32)

    nz_f = (y_all != 0).astype(np.float32)
    ix_nz = ix_tr[y_all[ix_tr] != 0]
    pnz_r = np.clip(pred_rd(*fit_rd(nz_f, ix_tr, 80000.0, sq=True), sq=True), 0.0, 1.0)
    edr_r = pred_rd(*fit_rd(y_all, ix_nz, 15000.0, sq=False), sq=False)
    p_rd = pw(pnz_r * edr_r, 1.5)
    print(f"[1. U-Shape 2-St Ridge]  P(nz) AUC={roc_auc_score(nz_va, pnz_r)*100:.2f}% | Dir-IC={moon_ics(y_va[y_va!=0], edr_r[y_va!=0], m_va[y_va!=0]).mean():.4f} | FULL IC={moon_ics(y_va, p_rd, m_va).mean():.5f}")

    # 2. Clean 2-Stage TabM (ICLR 2025 per-head loss, heavy dropout, ZERO noisy Pearson loss!)
    t1 = time.time()
    pnz_t, edr_t = train_tabm_2stage(X_all, y_all, ix_tr, ix_va, ushape=True, epochs=5, bs=2048, lr=6e-4, wd=0.05)
    p_tm = pw(pnz_t * edr_t, 1.5)
    print(f"[2. Clean 2-St TabM]     P(nz) AUC={roc_auc_score(nz_va, pnz_t)*100:.2f}% | Dir-IC={moon_ics(y_va[y_va!=0], edr_t[y_va!=0], m_va[y_va!=0]).mean():.4f} | FULL IC={moon_ics(y_va, p_tm, m_va).mean():.5f} ({time.time()-t1:.1f}s)")

    # 3. Cross-Stage Hybrids & Blend!
    print("\n=== CROSS-STAGE & ENSEMBLE SYNERGY (Val 723..772, 50 OOS moons) ===")
    for name, arr in [
        ("TabM P(nz) x Ridge E[y|nz]", pw(pnz_t * edr_r, 1.5)),
        ("Ridge P(nz) x TabM E[y|nz]", pw(pnz_r * edr_t, 1.5)),
        ("Avg P(nz) x Avg E[y|nz]",    pw((0.5*pnz_r + 0.5*pnz_t) * (0.5*edr_r + 0.5*edr_t), 1.5)),
        ("0.5*Ridge + 0.5*TabM",       0.5 * (p_rd / (np.std(p_rd)+1e-8)) + 0.5 * (p_tm / (np.std(p_tm)+1e-8))),
        ("0.4*Ridge + 0.6*TabM",       0.4 * (p_rd / (np.std(p_rd)+1e-8)) + 0.6 * (p_tm / (np.std(p_tm)+1e-8))),
        ("0.6*Ridge + 0.4*TabM",       0.6 * (p_rd / (np.std(p_rd)+1e-8)) + 0.4 * (p_tm / (np.std(p_tm)+1e-8))),
    ]:
        ics = moon_ics(y_va, arr, m_va)
        print(f"  {name:30s} | Mean IC={ics.mean():.5f} | Std={ics.std():.4f} | Sharpe={ics.mean()/ics.std()*np.sqrt(52):.2f}")

if __name__ == "__main__":
    main()
