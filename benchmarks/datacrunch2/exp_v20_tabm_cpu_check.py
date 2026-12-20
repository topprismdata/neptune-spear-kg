#!/usr/bin/env python3
"""Low-RAM (<2 GB peak) 100-moon TabM-DualHead + U-Shape Two-Stage Ridge verification!"""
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
        if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
            ics.append(0.0)
        else:
            ics.append(float(np.corrcoef(yt, yp)[0, 1]))
    return np.asarray(ics, dtype=np.float64)

class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, k: int = 16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(k, out_f))
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.normal_(self.r, mean=1.0, std=0.12)
        nn.init.normal_(self.s, mean=1.0, std=0.12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x * self.r.unsqueeze(0), self.weight)
        return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

class TabMDualHeadPearson(nn.Module):
    def __init__(self, raw_dim: int, hidden: int = 192, k: int = 16, dropout: float = 0.25):
        super().__init__()
        self.k = k
        self.l1 = nn.Linear(raw_dim * 2, hidden)
        self.s1 = nn.Parameter(torch.ones(k, hidden))
        self.b1 = nn.Parameter(torch.zeros(k, hidden))
        nn.init.normal_(self.s1, mean=1.0, std=0.12)
        self.ln1 = nn.LayerNorm(hidden)
        self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.ln2 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head_nz = BatchEnsembleLinear(hidden // 2, 1, k=k)
        self.head_dir = BatchEnsembleLinear(hidden // 2, 1, k=k)
        self.log_power = nn.Parameter(torch.full((k,), float(np.log(1.35))))

    def forward(self, x_raw: torch.Tensor):
        xc = (x_raw - 0.5) * 2.0
        xu = (xc * xc - 0.45) * 2.0
        feat = torch.cat([xc, xu], dim=-1)
        h = self.l1(feat).unsqueeze(1) * self.s1.unsqueeze(0) + self.b1.unsqueeze(0)
        h = self.drop(F.silu(self.ln1(h)))
        h = self.drop(F.silu(self.ln2(self.l2(h))))
        logit_nz = self.head_nz(h).squeeze(-1)
        mu_dir = self.head_dir(h).squeeze(-1)
        y_raw = torch.sigmoid(logit_nz) * mu_dir
        pw = self.log_power.exp().clamp(0.8, 2.2).unsqueeze(0)
        y_ic = torch.sign(y_raw) * (y_raw.abs().clamp_min(1e-7) ** pw)
        return y_ic, logit_nz, mu_dir

def main():
    t0 = time.time()
    torch.set_num_threads(8)
    dev = "cpu"  # Zero unified-memory clash on local Mac; gcp-gpu runs CUDA!
    # Load ONLY moons >= 473 (last 300 moons = ~600k rows = 2.5GB float32)
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"), filters=[("moon", ">=", 473)])
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"), filters=[("moon", ">=", 473)])
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    moons = X_df["moon"].to_numpy(dtype=np.int32)
    y_all = y_df["target"].to_numpy(dtype=np.float32)
    X_all = X_df[fcols].to_numpy(dtype=np.float32)
    del X_df, y_df; gc.collect()
    print(f"Loaded {X_all.shape} (moons 473..781) in {time.time()-t0:.1f}s")

    # Quick Fold B check: train 473..717 (245m), purge 718..722, val 723..772 (50 OOS moons)
    ix_tr = np.flatnonzero(moons <= 717)
    ix_va = np.flatnonzero((moons >= 723) & (moons <= 772))
    m_tr = moons[ix_tr]
    slices = [ix_tr[m_tr == m] for m in np.unique(m_tr) if (m_tr == m).sum() >= 100]
    y_va, m_va = y_all[ix_va], moons[ix_va]

    # 1. CPU U-Shape Ridge on same 245m window for apples-to-apples comparison
    def fit_rd(X, y, ix, alpha, sq=False):
        d = X.shape[1] * (2 if sq else 1)
        XtX = np.zeros((d, d), dtype=np.float64)
        Xty = np.zeros(d, dtype=np.float64)
        sx = np.zeros(d, dtype=np.float64)
        sy = 0.0
        for s in range(0, len(ix), 50000):
            b = ix[s:s+50000]
            xc = (X[b] - 0.5) * 2.0
            xb = np.hstack([xc, xc * xc]) if sq else xc
            sx += xb.sum(axis=0, dtype=np.float64)
            sy += float(y[b].sum(dtype=np.float64))
        mux = sx / len(ix); muy = sy / len(ix)
        for s in range(0, len(ix), 50000):
            b = ix[s:s+50000]
            xc = (X[b] - 0.5) * 2.0
            xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
            yb = y[b].astype(np.float64) - muy
            XtX += xb.T @ xb; Xty += xb.T @ yb
        XtX[np.diag_indices(d)] += alpha
        w = np.linalg.solve(XtX, Xty)
        return mux, muy, w

    def pred_rd(X, ix, mux, muy, w, sq=False):
        xc = (X[ix] - 0.5) * 2.0
        xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
        return (xb @ w + muy).astype(np.float32)

    nz_f = (y_all != 0).astype(np.float32)
    ix_nz = ix_tr[y_all[ix_tr] != 0]
    t1 = time.time()
    p_nz_r = np.clip(pred_rd(X_all, ix_va, *fit_rd(X_all, nz_f, ix_tr, 80000.0, sq=True), sq=True), 0.0, 1.0)
    e_dr_r = pred_rd(X_all, ix_va, *fit_rd(X_all, y_all, ix_nz, 15000.0, sq=False), sq=False)
    p_ur = np.sign(p_nz_r * e_dr_r) * (np.abs(p_nz_r * e_dr_r) ** 1.5)
    print(f"[U-Shape 2-St Ridge (245m)] Val(723..772) IC={moon_ics(y_va, p_ur, m_va).mean():.5f} | P(nz) AUC={roc_auc_score((y_va!=0).astype(int), p_nz_r)*100:.2f}% ({time.time()-t1:.1f}s)")

    # 2. TabM-DualHead (K=16, h=192) on same 245m window (6 epochs smoke + real IC curve!)
    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    model = TabMDualHeadPearson(raw_dim=X_all.shape[1], hidden=192, k=16, dropout=0.25).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        et = time.time()
        model.train()
        for si in rng.permutation(len(slices)):
            ix = slices[si]
            xb = torch.from_numpy(X_all[ix]).to(dev)
            yb = torch.from_numpy(y_all[ix]).to(dev)
            nz = (yb != 0).float()
            y_ic, logit_nz, mu_dir = model(xb)
            yc = yb - yb.mean(); yn = yc.norm().clamp_min(1e-6)
            pc = y_ic - y_ic.mean(dim=0, keepdim=True); pn = pc.norm(dim=0).clamp_min(1e-6)
            pearson_loss = -((pc * yc.unsqueeze(1)).sum(dim=0) / (pn * yn)).mean()
            bce_nz = F.binary_cross_entropy_with_logits(logit_nz, nz.unsqueeze(1).expand_as(logit_nz))
            nzm = nz > 0.5
            mse_dir = F.mse_loss(mu_dir[nzm], yb[nzm].unsqueeze(1).expand_as(mu_dir[nzm])) if nzm.sum() > 5 else y_ic.sum() * 0.0
            loss = 1.0 * pearson_loss + 0.35 * bce_nz + 0.35 * mse_dir
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        if ep in (2, 4, 6):
            model.eval()
            p_tm = np.empty(len(ix_va), dtype=np.float32)
            pnz_tm = np.empty(len(ix_va), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(ix_va), 16384):
                    ix = ix_va[s:s+16384]
                    yi, ln, _ = model(torch.from_numpy(X_all[ix]).to(dev))
                    p_tm[s:s+16384] = yi.mean(dim=1).numpy()
                    pnz_tm[s:s+16384] = torch.sigmoid(ln).mean(dim=1).numpy()
            ic_tm = moon_ics(y_va, p_tm, m_va).mean()
            auc_tm = roc_auc_score((y_va != 0).astype(int), pnz_tm)
            bl = 0.45 * (p_ur / (np.std(p_ur)+1e-8)) + 0.55 * (p_tm / (np.std(p_tm)+1e-8))
            print(f"  [Ep {ep}/{epochs}] TabM IC={ic_tm:.5f} | P(nz) AUC={auc_tm*100:.2f}% | Blend(UR+TabM)={moon_ics(y_va, bl, m_va).mean():.5f} | pw={model.log_power.exp().mean().item():.2f} ({time.time()-et:.1f}s)")

if __name__ == "__main__":
    main()
