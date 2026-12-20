#!/usr/bin/env python3
"""DSE v2.0 Breakthrough Experiment on Apple MPS (100 OOS moons: 673..772):
1. Hypothesis v2.0-Fa (U-Shape Tail Physics for 88.2%-zero target!):
   - Stage 1 P(y!=0) is U-SHAPED (symmetric in (x - 0.5)^2)! Linear Ridge on x is BLIND to it!
   - Test adding (x - 0.5)^2 to Ridge Stage 1 P(y!=0) and signed cube (x-0.5)^3 to Stage 2 E[y|nz]!
   - Also check Correlation-Clustered Feature Families on U-Shape 2-Stage Ridge!
2. Hypothesis v2.0-Dao (TabM K=16 BatchEnsemble + Exact Per-Moon Differentiable Pearson Loss):
   - Feed centered x + U-shape (x-0.5)^2 + family stats to TabM (K=16, hidden=256)
   - Joint Dual-Head loss: -PerMoonPearson(pred, y) + aux BCE(P(nz)) + aux MSE_nz(E[y|nz])
   - Compare Solo TabM vs Solo U-Shape 2-St Ridge vs Ensemble!
"""

import os, time
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def ridge_xform_mps(X_np, y_np, tr_idx, va_idx, xform_fn, d_out, alpha=50000.0, dev="mps"):
    """Zero-copy GPU normal-equation Ridge with arbitrary on-the-fly feature transform!"""
    XtX = torch.zeros((d_out, d_out), dtype=torch.float32, device=dev)
    Xty = torch.zeros(d_out, dtype=torch.float32, device=dev)
    sx = torch.zeros(d_out, dtype=torch.float32, device=dev)
    sy = 0.0
    n_tot = len(tr_idx)
    bs = 49152
    for s in range(0, n_tot, bs):
        ix = tr_idx[s:s+bs]
        xb = xform_fn(torch.from_numpy(X_np[ix]).to(dev))
        yb = torch.from_numpy(y_np[ix]).to(dev)
        sx += xb.sum(dim=0)
        sy += float(yb.sum().item())
    mu_x = sx / float(n_tot)
    mu_y = sy / float(n_tot)
    for s in range(0, n_tot, bs):
        ix = tr_idx[s:s+bs]
        xb = xform_fn(torch.from_numpy(X_np[ix]).to(dev)) - mu_x
        yb = torch.from_numpy(y_np[ix]).to(dev) - mu_y
        XtX += xb.T @ xb
        Xty += xb.T @ yb
    XtX.diagonal().add_(alpha)
    w = torch.linalg.solve(XtX.cpu().double(), Xty.cpu().double()).float().to(dev)
    del XtX, Xty
    # Chunked val predict
    out = np.empty(len(va_idx), dtype=np.float32)
    for s in range(0, len(va_idx), bs):
        ix = va_idx[s:s+bs]
        xb = xform_fn(torch.from_numpy(X_np[ix]).to(dev)) - mu_x
        out[s:s+bs] = (xb @ w + mu_y).cpu().numpy()
    del mu_x, w
    if dev == "mps":
        torch.mps.empty_cache()
    return out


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
    """ICLR 2025 TabM (K=16) Dual-Head Architecture for Zero-Inflated Cross-Sectional Pearson IC!
    Inputs: [x_centered (d), u_shape_tail (d)] = 2*d dims (computed inside GPU forward = ZERO RAM overhead!)
    Outputs: y_hat = sigmoid(logit_nz) * mu_dir * scale_direct -> trained with Per-Moon Pearson IC + Aux BCE/MSE!
    """
    def __init__(self, raw_dim: int, hidden: int = 256, k: int = 16, dropout: float = 0.25):
        super().__init__()
        self.k = k
        self.l1 = BatchEnsembleLinear(raw_dim * 2, hidden, k=k)
        self.ln1 = nn.LayerNorm(hidden)
        self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.ln2 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        # 2 coupled heads: logit_nz (P(y!=0)) and mu_dir (E[y|y!=0])
        self.head_nz = BatchEnsembleLinear(hidden // 2, 1, k=k)
        self.head_dir = BatchEnsembleLinear(hidden // 2, 1, k=k)
        self.log_power = nn.Parameter(torch.full((k,), float(np.log(1.3))))

    def forward(self, x_raw: torch.Tensor):
        # Memory-lean TabM forward: compute shared Layer 1 projection without (N, K, 2*d) materialization!
        # Then apply rank-1 BatchEnsemble modulation (r, s, bias) per head K!
        xc = (x_raw - 0.5) * 2.0
        xu = (xc * xc - 0.45) * 2.0
        feat = torch.cat([xc, xu], dim=-1)  # (N, 2*d)
        # Apply r_k in loop-free matmul for tiny memory footprint: use F.linear(feat * r_k) per chunk or shared L1 + BE L2/Head
        h0 = F.linear(feat, self.l1.weight)  # (N, H)
        h = h0.unsqueeze(1) * self.l1.s.unsqueeze(0) + self.l1.bias.unsqueeze(0)
        h = self.drop(F.silu(self.ln1(h)))
        h = self.drop(F.silu(self.ln2(self.l2(h))))
        logit_nz = self.head_nz(h).squeeze(-1)   # (N, K)
        mu_dir = self.head_dir(h).squeeze(-1)    # (N, K)
        p_nz = torch.sigmoid(logit_nz)
        pw = self.log_power.exp().clamp(0.8, 2.2).unsqueeze(0)
        y_raw = p_nz * mu_dir
        y_ic = torch.sign(y_raw) * (y_raw.abs().clamp_min(1e-7) ** pw)
        return y_ic, logit_nz, mu_dir


def train_tabm_mps(X_np, y_np, moons, tr_idx, va_idx, epochs=12, k=16, hidden=256, seed=42, dev="mps"):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    # Pre-group train indices by moon
    m_tr = moons[tr_idx]
    slices = []
    for m in np.unique(m_tr):
        sub = tr_idx[m_tr == m]
        if len(sub) >= 100:
            slices.append(sub)

    model = TabMDualHeadPearson(raw_dim=X_np.shape[1], hidden=hidden, k=k, dropout=0.25).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        for si in rng.permutation(len(slices)):
            ix = slices[si]
            xb = torch.from_numpy(X_np[ix]).to(dev)
            yb = torch.from_numpy(y_np[ix]).to(dev)
            nz = (yb != 0).float()

            y_ic, logit_nz, mu_dir = model(xb)
            # 1. Exact Per-Moon Differentiable Pearson IC loss across ALL K heads!
            yc = yb - yb.mean()
            yn = yc.norm().clamp_min(1e-6)
            pc = y_ic - y_ic.mean(dim=0, keepdim=True)
            pn = pc.norm(dim=0).clamp_min(1e-6)
            pearson_loss = -((pc * yc.unsqueeze(1)).sum(dim=0) / (pn * yn)).mean()

            # 2. Auxiliary 2-Stage Supervision (exact Bayes decomposition!)
            bce_nz = F.binary_cross_entropy_with_logits(logit_nz, nz.unsqueeze(1).expand_as(logit_nz))
            nz_mask = nz > 0.5
            if nz_mask.sum() > 5:
                mse_dir = F.mse_loss(mu_dir[nz_mask], yb[nz_mask].unsqueeze(1).expand_as(mu_dir[nz_mask]))
            else:
                mse_dir = y_ic.sum() * 0.0

            loss = 1.0 * pearson_loss + 0.35 * bce_nz + 0.35 * mse_dir
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    out = np.empty(len(va_idx), dtype=np.float32)
    out_nz = np.empty(len(va_idx), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(va_idx), 16384):
            ix = va_idx[s:s+16384]
            xb = torch.from_numpy(X_np[ix]).to(dev)
            y_ic, logit_nz, _ = model(xb)
            out[s:s+16384] = y_ic.mean(dim=1).cpu().numpy()
            out_nz[s:s+16384] = torch.sigmoid(logit_nz).mean(dim=1).cpu().numpy()
    return out, out_nz


def main():
    t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"=== DATACRUNCH #2 v2.0 EXPERIMENT (device={dev}) ===")
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"))
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"))
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    moons = X_df["moon"].to_numpy(dtype=np.int32)
    y_all = y_df["target"].to_numpy(dtype=np.float32)
    X_all = X_df[fcols].to_numpy(dtype=np.float32, copy=False)
    del X_df, y_df
    d = X_all.shape[1]
    print(f"Loaded {X_all.shape} in {time.time()-t0:.1f}s")

    def x_lin(t):
        return (t - 0.5) * 2.0

    def x_ushape(t):
        xc = (t - 0.5) * 2.0
        return torch.cat([xc, xc * xc], dim=-1)

    def x_sq_only(t):
        xc = (t - 0.5) * 2.0
        return xc * xc

    def x_cubic(t):
        xc = (t - 0.5) * 2.0
        return torch.cat([xc, xc * xc * xc], dim=-1)

    def pw(a, p):
        return np.sign(a) * (np.abs(a) ** p)

    folds = [(667, 673, 722), (717, 723, 772)]
    res = {k: [] for k in ["lin_2st", "ushape_nz_lin_dir", "ushape_nz_cubic_dir", "tabm_dual_416", "tabm_dual_full", "ens_us_tabm", "ens_us_tabm_full"]}
    ys, ms = [], []

    for fi, (tr_end, vs, ve) in enumerate(folds, 1):
        ft = time.time()
        ix_full = np.flatnonzero(moons <= tr_end)
        ix_416 = np.flatnonzero((moons > tr_end - 416) & (moons <= tr_end))
        ix_nz_full = ix_full[y_all[ix_full] != 0]
        ix_va = np.flatnonzero((moons >= vs) & (moons <= ve))
        y_va, m_va = y_all[ix_va], moons[ix_va]
        ys.append(y_va); ms.append(m_va)
        nz_f = (y_all != 0).astype(np.float32)

        # 1. Baseline Linear 2-Stage Ridge (FULL history!)
        pnz_lin = np.clip(ridge_xform_mps(X_all, nz_f, ix_full, ix_va, x_lin, d, alpha=120000.0, dev=dev), 0.0, 1.0)
        edir_lin = ridge_xform_mps(X_all, y_all, ix_nz_full, ix_va, x_lin, d, alpha=30000.0, dev=dev)
        p_lin2 = pw(pnz_lin * edir_lin, 1.5)
        res["lin_2st"].append(p_lin2)

        # 2. ORIGINAL U-SHAPE HYPOTHESIS: P(y!=0) from [x, (x-0.5)^2]!
        pnz_u = np.clip(ridge_xform_mps(X_all, nz_f, ix_full, ix_va, x_ushape, 2 * d, alpha=200000.0, dev=dev), 0.0, 1.0)
        p_u_lin = pw(pnz_u * edir_lin, 1.5)
        res["ushape_nz_lin_dir"].append(p_u_lin)

        # 3. U-SHAPE P(nz) x CUBIC E[y|nz] (signed tail amplification!)
        edir_cub = ridge_xform_mps(X_all, y_all, ix_nz_full, ix_va, x_cubic, 2 * d, alpha=50000.0, dev=dev)
        p_u_cub = pw(pnz_u * edir_cub, 1.5)
        res["ushape_nz_cubic_dir"].append(p_u_cub)

        # Diagnostic: AUC of P(y!=0)!!
        from sklearn.metrics import roc_auc_score
        auc_lin = roc_auc_score((y_va != 0).astype(int), pnz_lin)
        auc_u = roc_auc_score((y_va != 0).astype(int), pnz_u)
        print(f"  [F{fi}] P(y!=0) ROC-AUC: Linear={auc_lin*100:.2f}% -> U-Shape={auc_u*100:.2f}% ({(auc_u-auc_lin)*100:+.2f}%!)")
        print(f"  [F{fi}] Ridge 2-St IC: Linear={moon_ics(y_va, p_lin2, m_va).mean():.5f} | U-Shape+LinDir={moon_ics(y_va, p_u_lin, m_va).mean():.5f} | U-Shape+CubDir={moon_ics(y_va, p_u_cub, m_va).mean():.5f} ({time.time()-ft:.1f}s)")

        # 4. TabM-DualHead (K=16, h=192) on 416 moons!
        tm_t0 = time.time()
        p_tm4, pnz_tm4 = train_tabm_mps(X_all, y_all, moons, ix_416, ix_va, epochs=12, k=16, hidden=192, seed=42, dev=dev)
        res["tabm_dual_416"].append(p_tm4)
        print(f"  [F{fi}] TabM-DualHead(416m, K=16) IC={moon_ics(y_va, p_tm4, m_va).mean():.5f} | P(nz) AUC={roc_auc_score((y_va!=0).astype(int), pnz_tm4)*100:.2f}% ({time.time()-tm_t0:.1f}s)")

        # 5. TabM-DualHead (K=16, h=192) on FULL history!
        tm_t1 = time.time()
        p_tmf, pnz_tmf = train_tabm_mps(X_all, y_all, moons, ix_full, ix_va, epochs=10, k=16, hidden=192, seed=137, dev=dev)
        res["tabm_dual_full"].append(p_tmf)
        print(f"  [F{fi}] TabM-DualHead(FULL, K=16) IC={moon_ics(y_va, p_tmf, m_va).mean():.5f} | P(nz) AUC={roc_auc_score((y_va!=0).astype(int), pnz_tmf)*100:.2f}% ({time.time()-tm_t1:.1f}s)")

        # Scale-preserving blend (NO std_by_moon!) — use winning U-Shape+LinDir!
        def sc(a): return a / (float(np.std(a)) + 1e-8)
        e1 = 0.45 * sc(p_u_lin) + 0.55 * sc(p_tm4)
        e2 = 0.30 * sc(p_u_lin) + 0.35 * sc(p_tm4) + 0.35 * sc(p_tmf)
        res["ens_us_tabm"].append(e1)
        res["ens_us_tabm_full"].append(e2)
        print(f"  [F{fi}] ENS(U-Shape+TabM416)={moon_ics(y_va, e1, m_va).mean():.5f} | ENS(+TabMFull)={moon_ics(y_va, e2, m_va).mean():.5f}")

    y_cat = np.concatenate(ys); m_cat = np.concatenate(ms)
    print("\n=== DATACRUNCH #2 v2.0 RESULTS (100 OOS MOONS: 673..772 | v0.1=0.04800, lgb2st416=0.05178) ===")
    for k, pl in res.items():
        ics = moon_ics(y_cat, np.concatenate(pl), m_cat)
        print(f"  {k:22s} | Mean IC={ics.mean():.5f} | Std={ics.std():.4f} | AnnSharpe={ics.mean()/ics.std()*np.sqrt(52):.2f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
