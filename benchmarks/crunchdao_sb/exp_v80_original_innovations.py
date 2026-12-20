#!/usr/bin/env python3
"""Controlled Experiment F (DSE v8.0 Original Innovations):
3-Arm Apples-to-Apples FULL-HORIZON TS-AUC Ablation on locked 8,000-train / 2,000-val:
  - Innovation #1: Orthonormal Legendre PIT Density-Ratio Basis [L1, L2, L3, L4, L1*L1_lag, L2*L2_lag]
                   + Fligner + Klotz + log_d2x2 + log_u2 (14-dim Unit-Covariate Pivotal Stream)
  - Innovation #2: Self-Distilled Offline Oracle Teacher (5-fold OOF on train-only!) ->
                   Soft Detectability Targets + Detectability-Weighted Pairwise TS-AUC Loss!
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
from scipy import stats
from scipy.special import ndtri
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import DGPRegimeProfiler
from v7_gru_engine import build_v7_context_from_profiler

DATA_DIR = os.path.join(LIVE_DIR, "data")


def _norm_ppf_fast(p: np.ndarray) -> np.ndarray:
    return ndtri(np.clip(p, 1e-4, 1.0 - 1e-4))


def extract_v80_pit_stream(x_hist: np.ndarray, x_online: np.ndarray):
    """Original Innovation #1: 14-dim Orthonormal Legendre PIT + Copula + Fligner/Klotz + log_d2x2 stream."""
    p = DGPRegimeProfiler(x_hist)
    n = len(x_online)
    xh = np.asarray(x_hist, dtype=np.float64)
    xo = np.where(np.isfinite(x_online), np.asarray(x_online, dtype=np.float64), p.mu_h)

    tail12 = xh[-12:] if len(xh) >= 12 else np.pad(xh, (12 - len(xh), 0), constant_values=p.mu_h)
    buf = np.concatenate([tail12, xo])
    X12 = np.column_stack([np.ones(n)] + [buf[11 - k : 11 + n - k] for k in range(12)])
    u12 = np.clip((xo - X12 @ p.w12) / p.sd_e12, -8.0, 8.0)

    u2 = u12 * u12
    logu2 = np.log(u2 + 1e-2)
    lv_buf = np.concatenate([np.asarray(p.lv_tail5, dtype=np.float64), logu2])
    Xlv = np.column_stack([np.ones(n)] + [lv_buf[4 - k : 4 + n - k] for k in range(5)])
    arch_err = np.clip((logu2 - Xlv @ p.w_arch) / p.sd_arch, -6.0, 6.0)

    # Probability Integral Transform (PIT): v_t = F_h(u_t) ~ Uniform(0, 1) under H0!
    n_cdf = float(len(p.uh_sorted))
    v = (np.searchsorted(p.uh_sorted, u12, side="right") + 0.5) / (n_cdf + 1.0)
    va = (np.searchsorted(p.uha_sorted, np.abs(u12), side="right") + 0.5) / (n_cdf + 1.0)
    s = 2.0 * v - 1.0  # in (-1, 1)

    # Exact Orthonormal Legendre Polynomials on [-1, 1] (E[L_k]=0, Var[L_k]=1 under Uniform!)
    L1 = math.sqrt(3.0) * s                                             # Location (Mann-Whitney)
    L2 = math.sqrt(5.0) * 0.5 * (3.0 * s * s - 1.0)                     # Scale (Mood)
    L3 = math.sqrt(7.0) * 0.5 * (5.0 * s**3 - 3.0 * s)                  # Skewness
    L4 = math.sqrt(9.0) * 0.125 * (35.0 * s**4 - 30.0 * s**2 + 3.0)     # Kurtosis / Heavy-tail

    # Exact Copula Lag-1 Orthonormal Dependence Basis
    L1_prev = np.concatenate([[0.0], L1[:-1]])
    L2_prev = np.concatenate([[0.0], L2[:-1]])
    C1 = np.clip(L1 * L1_prev, -6.0, 6.0)                               # Non-linear ACF Copula
    C2 = np.clip(L2 * L2_prev, -6.0, 6.0)                               # Volatility-Clustering Copula

    # Fligner-Killeen (#1 uni_AUC 61.83%) & Klotz Normal-Scores Scale
    z_flig = np.clip((_norm_ppf_fast(0.5 + 0.5 * va) ** 2 - 1.0) / 1.4142, -6.0, 6.0)
    z_klotz = np.clip((_norm_ppf_fast(v) ** 2 - 1.0) / 1.4142, -6.0, 6.0)

    # Signed log(u12^2) + Signed log(d2x^2) (#5 60.30%, orthogonal!)
    z_logu2 = np.clip((logu2 - p.mu_logu2_h) / max(p.sd_logu2_h, 0.2), -6.0, 6.0)
    d2xh = np.diff(xh, n=2) if len(xh) >= 4 else np.array([0.0])
    ld2h = np.log(d2xh * d2xh + 1e-2)
    mu_ld2, sd_ld2 = float(np.mean(ld2h)), max(float(np.std(ld2h)), 0.2)
    d2xo = buf[12:] - 2.0 * buf[11:-1] + buf[10:-2]
    z_ld2 = np.clip((np.log(d2xo * d2xo + 1e-2) - mu_ld2) / sd_ld2, -6.0, 6.0)

    sn_inc = np.clip((u2 - 1.0) / max(p.sn_u2, 0.2), -6.0, 8.0)
    rz = np.clip((xo - p.mu_h) / p.sd_h, -8.0, 8.0)

    seq = np.column_stack(
        [L1, L2, L3, L4, C1, C2, z_flig, z_klotz, z_logu2, z_ld2, u12, arch_err, sn_inc, rz]
    ).astype(np.float32)
    np.nan_to_num(seq, copy=False, nan=0.0, posinf=6.0, neginf=-6.0)
    return seq, build_v7_context_from_profiler(p), p


def compute_oof_oracle_detectability(x_hists, x_onlines, taus, tr_idx) -> np.ndarray:
    """Original Innovation #2: 5-fold OOF Offline Oracle Teacher (TRAIN-ONLY, ZERO LEAKAGE!).
    Returns soft detectability d_i in [0, 1] for each training series.
    """
    feats = []
    labels = []
    for i in tr_idx:
        xh, xo, tau = x_hists[i], x_onlines[i], taus[i]
        p = DGPRegimeProfiler(xh)
        nh = len(xh)
        Xh12 = np.column_stack([np.ones(nh - 12)] + [xh[11 - k : nh - 1 - k] for k in range(12)])
        uh = np.clip((xh[12:] - Xh12 @ p.w12) / p.sd_e12, -8, 8)
        if tau is None or tau >= len(xo) - 5:
            xp = xo[len(xo) // 2 :]
            lbl = 0
        else:
            xp = xo[tau:]
            lbl = 1
        tail12 = xh[-12:]
        buf = np.concatenate([tail12, xp])
        X12 = np.column_stack([np.ones(len(xp))] + [buf[11 - k : 11 + len(xp) - k] for k in range(12)])
        u12 = np.clip((xp - X12 @ p.w12) / p.sd_e12, -8, 8)
        s_logu2 = float(np.mean(np.log(u12 * u12 + 1e-2)) - p.mu_logu2_h)
        s_uvar = float(np.log(np.var(u12) + 1e-4))
        flig_u = float(np.log1p(stats.fligner(uh, u12).statistic)) if len(u12) >= 5 else 0.0
        mood_u = float(abs(stats.mood(uh, u12).statistic)) if len(u12) >= 5 else 0.0
        w1_u = float(stats.wasserstein_distance(uh, u12)) if len(u12) >= 5 else 0.0
        d2h = np.diff(xh, n=2); d2p = np.diff(xp, n=2)
        ld2 = float(np.log((np.var(d2p) + 1e-8) / (np.var(d2h) + 1e-8))) if len(d2p) >= 5 else 0.0
        feats.append([s_logu2, s_uvar, flig_u, mood_u, w1_u, ld2, math.log1p(len(xp))])
        labels.append(lbl)

    X_or = np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    y_or = np.asarray(labels, dtype=np.int32)
    oof = np.full(len(tr_idx), 0.5, dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_f, va_f in skf.split(X_or, y_or):
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=4.0, random_state=42)
        clf.fit(X_or[tr_f], y_or[tr_f])
        oof[va_f] = clf.predict_proba(X_or[va_f])[:, 1]
    print(f"  [Offline Oracle Teacher 5-fold OOF AUC] = {roc_auc_score(y_or, oof)*100:.2f}%")
    return oof


class PivotalPITNeuralCUSUMGRU(nn.Module):
    def __init__(self, in_dim=14, ctx_dim=12, hidden_dim=64, n_cusum=24, dropout=0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_cusum = n_cusum
        self.in_proj = nn.Linear(in_dim, 48)
        self.film_gamma = nn.Linear(ctx_dim, 48)
        self.film_beta = nn.Linear(ctx_dim, 48)
        self.h0_proj = nn.Linear(ctx_dim, 2 * hidden_dim)
        self.cs_l1 = nn.Linear(48, 36)
        self.cs_l2 = nn.Linear(36, n_cusum)
        self.gru = nn.GRU(48 + n_cusum, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.hd_l1 = nn.Linear(hidden_dim + n_cusum, 48)
        self.hd_drop = nn.Dropout(dropout)
        self.hd_l2 = nn.Linear(48, 1)

    def forward(self, seq, ctx):
        B = seq.size(0)
        gamma = 1.0 + 0.3 * torch.tanh(self.film_gamma(ctx)).unsqueeze(1)
        beta = 0.3 * torch.tanh(self.film_beta(ctx)).unsqueeze(1)
        z = F.silu(self.in_proj(seq) * gamma + beta)
        inc = torch.tanh(self.cs_l2(torch.tanh(self.cs_l1(z)))) * 0.5
        S = torch.cumsum(inc, dim=1)
        S_pad = torch.cat([torch.zeros(B, 1, self.n_cusum, device=seq.device), S], dim=1)
        rmin, _ = torch.cummin(S_pad, dim=1)
        cusum = torch.log1p(F.relu(S - rmin[:, 1:, :]))
        h0 = torch.tanh(self.h0_proj(ctx)).view(B, 2, self.hidden_dim).transpose(0, 1).contiguous()
        h_out, _ = self.gru(torch.cat([z, cusum], dim=-1), h0)
        h_mid = self.hd_drop(F.silu(self.hd_l1(torch.cat([h_out, cusum], dim=-1))))
        return self.hd_l2(h_mid).squeeze(-1)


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


def weighted_ts_auc_loss(logits, Y_hard, M, W_pos, n_steps=32):
    B, T = logits.shape
    step_idx = torch.linspace(2, max(2, T - 1), steps=min(n_steps, max(1, T - 2)), device=logits.device).long()
    losses = []
    for t in step_idx:
        m = M[:, t] > 0.5
        if m.sum() < 4: continue
        lt = logits[m, t]
        yt = Y_hard[m, t]
        wt = W_pos[m]
        pos_mask = yt > 0.5
        neg_mask = yt < 0.5
        if pos_mask.sum() == 0 or neg_mask.sum() == 0: continue
        pos = lt[pos_mask]
        neg = lt[neg_mask]
        pw = wt[pos_mask].unsqueeze(1)
        pair_loss = F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))) * pw
        losses.append(pair_loss.sum() / (pw.sum() * neg.size(0)).clamp_min(1.0))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def run_arm(name, seqs, ctxs, taus, tr_idx, va_idx, oracle_d=None, epochs=12):
    t0 = time.time()
    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    sorted_tr = sorted(tr_idx, key=lambda i: len(seqs[i]))
    model = PivotalPITNeuralCUSUMGRU(in_dim=14, ctx_dim=12, hidden_dim=64, n_cusum=24, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def make_batch(idxs):
        max_len = max(len(seqs[i]) for i in idxs)
        B = len(idxs)
        S = np.zeros((B, max_len, 14), dtype=np.float32)
        C = np.stack([ctxs[i] for i in idxs], axis=0)
        Yh = np.zeros((B, max_len), dtype=np.float32)
        Ys = np.zeros((B, max_len), dtype=np.float32)
        M = np.zeros((B, max_len), dtype=np.float32)
        W = np.ones(B, dtype=np.float32)
        for b, i in enumerate(idxs):
            n = len(seqs[i])
            S[b, :n] = seqs[i]
            M[b, :n] = 1.0
            if taus[i] is not None and 0 <= taus[i] < n:
                Yh[b, taus[i] : n] = 1.0
                if oracle_d is not None and i in oracle_d:
                    d_i = float(oracle_d[i])
                    Ys[b, taus[i] : n] = 0.55 + 0.45 * d_i
                    W[b] = 0.40 + 0.60 * d_i
                else:
                    Ys[b, taus[i] : n] = 1.0
        return torch.from_numpy(S), torch.from_numpy(C), torch.from_numpy(Yh), torch.from_numpy(Ys), torch.from_numpy(M), torch.from_numpy(W)

    for ep in range(1, epochs + 1):
        model.train()
        batches = [sorted_tr[s : s + 64] for s in range(0, len(sorted_tr), 64)]
        rng.shuffle(batches)
        for bi in batches:
            S, C, Yh, Ys, M, W = make_batch(bi)
            lg = model(S, C)
            bce = (F.binary_cross_entropy_with_logits(lg, Ys, reduction="none") * M).sum() / M.sum().clamp_min(1.0)
            rl = weighted_ts_auc_loss(lg, Yh, M, W, n_steps=32)
            loss = 0.40 * bce + 0.60 * rl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds, v_taus = [], []
    with torch.no_grad():
        for s in range(0, len(va_idx), 64):
            bi = va_idx[s : s + 64]
            S, C, _, _, _, _ = make_batch(bi)
            lg = model(S, C).numpy()
            for b, i in enumerate(bi):
                preds.append(lg[b, : len(seqs[i])])
                v_taus.append(taus[i])
    auc, per = compute_full_ts_auc(preds, v_taus)
    print(f"=== {name} ({time.time()-t0:.1f}s) ===")
    print(f"  SOLO FULL TS-AUC = {auc*100:.4f}% | t10={per[10]*100:.2f} t50={per[50]*100:.2f} t100={per[100]*100:.2f} t200={per[200]*100:.2f} t400={per[400]*100:.2f} t650={per[650]*100:.2f} t950={per[950]*100:.2f}")
    return preds


def main():
    t0 = time.time()
    torch.set_num_threads(8)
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

    x_hists, x_onlines, seqs, ctxs, taus = [], [], [], [], []
    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]; pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        sq, cx, _ = extract_v80_pit_stream(xh, xo)
        x_hists.append(xh); x_onlines.append(xo)
        seqs.append(sq); ctxs.append(cx)
        taus.append(tau_map.get(sid))
        if (idx + 1) % 2500 == 0:
            print(f"  Extracted 14-dim PIT stream {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    tr_idx = list(range(8000))
    va_idx = list(range(8000, 10000))

    print("Computing 5-Fold OOF Offline Oracle Detectability (train-only)...")
    oof_d = compute_oof_oracle_detectability(x_hists, x_onlines, taus, tr_idx)
    oracle_d = {tr_idx[k]: float(oof_d[k]) for k in range(len(tr_idx))}

    p_arm3 = run_arm("Arm 3: Innovation #1 + #2 (+ Self-Distilled Oracle Soft Targets)", seqs, ctxs, taus, tr_idx, va_idx, oracle_d=oracle_d, epochs=12)


if __name__ == "__main__":
    main()
