#!/usr/bin/env python3
"""Controlled Experiment B (DSE v7.1-Dao):
Benchmark upgraded 20-dim Causal FiLM-Conv-GRU + 24-ch Page Neural-CUSUM
(with Causal Multi-Scale Dilated Conv1D stem d=1,4 + 0.75*TS-AUC(48-step) loss)
on the locked 8,000-train / 2,000-val official ADIA Lab Real-Time holdout!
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import DGPRegimeProfiler
from v7_gru_engine import build_v7_context_from_profiler

DATA_DIR = os.path.join(LIVE_DIR, "data")
EVAL_STEPS = (10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 950)


def extract_v71_sequence_20(x_hist: np.ndarray, x_online: np.ndarray):
    """Vectorized 20-channel causal instantaneous micro-stream (T, 20) + 12-dim SBO ctx."""
    p = DGPRegimeProfiler(x_hist)
    n = len(x_online)
    xh = np.asarray(x_hist, dtype=np.float64)
    xo = np.asarray(x_online, dtype=np.float64)
    xo = np.where(np.isfinite(xo), xo, p.mu_h)

    tail12 = xh[-12:] if len(xh) >= 12 else np.pad(xh, (12 - len(xh), 0), constant_values=p.mu_h)
    buf = np.concatenate([tail12, xo])

    X12 = np.column_stack([np.ones(n)] + [buf[11 - k : 11 + n - k] for k in range(12)])
    u12 = np.clip((xo - X12 @ p.w12) / p.sd_e12, -8.0, 8.0)

    x1c = np.clip(buf[11 : 11 + n], -6.0, 6.0)
    x2c = np.clip(buf[10 : 10 + n], -6.0, 6.0)
    x3c = np.clip(buf[9 : 9 + n], -6.0, 6.0)
    Xnl = np.column_stack([np.ones(n), x1c, x2c, x3c, x1c * x1c, np.abs(x1c), x1c * x2c])
    unl = np.clip((xo - Xnl @ p.w_nl) / p.sd_enl, -8.0, 8.0)

    u2 = u12 * u12
    logu2 = np.log(u2 + 1e-2)
    lv_buf = np.concatenate([np.asarray(p.lv_tail5, dtype=np.float64), logu2])
    Xlv = np.column_stack([np.ones(n)] + [lv_buf[4 - k : 4 + n - k] for k in range(5)])
    arch_err = np.clip((logu2 - Xlv @ p.w_arch) / p.sd_arch, -6.0, 6.0)

    n_cdf = float(len(p.uh_sorted))
    ru = np.searchsorted(p.uh_sorted, u12, side="right") / n_cdf - 0.5
    rua = np.searchsorted(p.uha_sorted, np.abs(u12), side="right") / n_cdf - 0.5

    # Raw x empirical CDF rank + Mood dispersion rank (2nd-place champion #1 feature)
    xh_sorted = np.sort(xh)
    n_xh = float(len(xh_sorted))
    rx = np.searchsorted(xh_sorted, xo, side="right") / n_xh - 0.5
    rxa = np.abs(rx) - 0.25

    rz = np.clip((xo - p.mu_h) / p.sd_h, -8.0, 8.0)
    dx = np.clip((buf[12:] - buf[11:-1]) / p.sd_h, -8.0, 8.0)
    d2x = np.clip((buf[12:] - 2.0 * buf[11:-1] + buf[10:-2]) / p.sd_h, -8.0, 8.0)
    sn_inc = np.clip((u2 - 1.0) / max(p.sn_u2, 0.2), -6.0, 8.0)

    # Robust MAD Z-score
    med_h = float(np.median(xh))
    mad_h = max(float(np.median(np.abs(xh - med_h))) * 1.4826, 1e-4)
    mad_z = np.clip((xo - med_h) / mad_h, -8.0, 8.0)

    # Lag-1, Lag-2 residual autocorrelation shift + HTW-GARCH QFS step
    u_prev1 = np.concatenate([[0.0], u12[:-1]])
    u_prev2 = np.concatenate([[0.0, 0.0], u12[:-2]])
    u_acf1 = np.clip(u12 * u_prev1, -8.0, 8.0)
    u_acf2 = np.clip(u12 * u_prev2, -8.0, 8.0)
    qfs_step = np.clip((u2 - 1.0) * (u_prev1 * u_prev1), -8.0, 8.0)

    # Instantaneous fast/slow EWMA variance ratio (vectorized exact recurrence)
    ef = np.empty(n, dtype=np.float64)
    es = np.empty(n, dtype=np.float64)
    vf = 1.0
    vs = 1.0
    for i in range(n):
        ui2 = u2[i]
        vf = 0.85 * vf + 0.15 * ui2
        vs = 0.98 * vs + 0.02 * ui2
        ef[i] = vf
        es[i] = vs
    vol_ratio = np.clip(np.log((ef + 0.05) / (es + 0.05)), -4.0, 4.0)

    seq = np.column_stack(
        [
            rz,
            np.abs(rz),
            dx,
            d2x,
            mad_z,
            rx,
            rxa,
            u12,
            np.abs(u12) - p.mad_u,
            u2 - 1.0,
            (logu2 - p.mu_logu2_h) / p.sd_logu2_h,
            unl * unl - 1.0,
            arch_err,
            ru,
            rua,
            sn_inc,
            u_acf1,
            u_acf2,
            qfs_step,
            vol_ratio,
        ]
    ).astype(np.float32)
    np.nan_to_num(seq, copy=False, nan=0.0, posinf=8.0, neginf=-8.0)
    return seq, build_v7_context_from_profiler(p)


class CausalFiLMConvCUSUMGRU(nn.Module):
    def __init__(self, in_dim=20, ctx_dim=12, hidden_dim=80, n_cusum=24):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_cusum = n_cusum
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.film_gamma = nn.Linear(ctx_dim, hidden_dim)
        self.film_beta = nn.Linear(ctx_dim, hidden_dim)
        self.h0_proj = nn.Linear(ctx_dim, 2 * hidden_dim)

        # Causal Multi-Scale Dilated Depthwise-Separable Conv1D stem (k=3, d=1 & d=4)
        self.conv_d1 = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, dilation=1, groups=hidden_dim // 2)
        self.conv_d4 = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, dilation=4, groups=hidden_dim // 2)
        self.conv_mix = nn.Linear(hidden_dim, hidden_dim)

        # Learnable 24-ch Page Neural-CUSUM
        self.cs_l1 = nn.Linear(hidden_dim, 40)
        self.cs_l2 = nn.Linear(40, n_cusum)

        # 2-Layer Causal GRU
        self.gru = nn.GRU(hidden_dim + n_cusum, hidden_dim, num_layers=2, batch_first=True)

        # Output Head
        self.hd_l1 = nn.Linear(hidden_dim + n_cusum, 48)
        self.hd_l2 = nn.Linear(48, 1)

    def forward(self, seq, ctx):
        # seq: (B, T, 20), ctx: (B, 12)
        gamma = 1.0 + 0.3 * torch.tanh(self.film_gamma(ctx)).unsqueeze(1)
        beta = 0.3 * torch.tanh(self.film_beta(ctx)).unsqueeze(1)
        z0 = F.silu(self.in_proj(seq) * gamma + beta)  # (B, T, H)

        # Causal dilated conv stem (pad strictly on the LEFT!)
        zt = z0.transpose(1, 2)  # (B, H, T)
        c1 = self.conv_d1(F.pad(zt, (2, 0)))  # (B, H/2, T)
        c4 = self.conv_d4(F.pad(zt, (8, 0)))  # (B, H/2, T)
        c_cat = torch.cat([c1, c4], dim=1).transpose(1, 2)  # (B, T, H)
        z = z0 + 0.35 * F.silu(self.conv_mix(c_cat))

        # Exact parallel Page Neural-CUSUM
        inc = torch.tanh(self.cs_l2(torch.tanh(self.cs_l1(z)))) * 0.5
        S = torch.cumsum(inc, dim=1)
        S_min = torch.cummin(torch.cat([torch.zeros_like(S[:, :1, :]), S], dim=1), dim=1).values[:, 1:, :]
        cusum = torch.log1p(F.relu(S - S_min))

        # Initial hidden states from SBO historical context
        h0_raw = torch.tanh(self.h0_proj(ctx))
        h0 = torch.stack([h0_raw[:, : self.hidden_dim], h0_raw[:, self.hidden_dim :]], dim=0).contiguous()

        out, _ = self.gru(torch.cat([z, cusum], dim=-1), h0)
        h_mid = F.silu(self.hd_l1(torch.cat([out, cusum], dim=-1)))
        return self.hd_l2(h_mid).squeeze(-1)


def ts_auc_loss(logits, Y, M, n_steps=48):
    B, T = logits.shape
    step_idx = torch.linspace(5, max(5, T - 1), steps=min(n_steps, max(1, T - 5)), device=logits.device).long()
    losses = []
    for t in step_idx:
        mt = M[:, t] > 0.5
        if mt.sum() < 4:
            continue
        lt = logits[mt, t]
        yt = Y[mt, t]
        pos = lt[yt > 0.5]
        neg = lt[yt < 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)
        losses.append(F.softplus(-diff).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def eval_holdout(model, seqs, ctxs, taus, va_idx, device):
    model.eval()
    y_by_t = {t: [] for t in EVAL_STEPS}
    p_by_t = {t: [] for t in EVAL_STEPS}
    with torch.no_grad():
        for s in range(0, len(va_idx), 64):
            b_idx = va_idx[s : s + 64]
            max_len = max(len(seqs[i]) for i in b_idx)
            B = len(b_idx)
            S = np.zeros((B, max_len, 20), dtype=np.float32)
            C = np.stack([ctxs[i] for i in b_idx], axis=0)
            for b, i in enumerate(b_idx):
                S[b, : len(seqs[i])] = seqs[i]
            logits = model(torch.from_numpy(S).to(device), torch.from_numpy(C).to(device)).cpu().numpy()
            for b, i in enumerate(b_idx):
                n = len(seqs[i])
                tau = taus[i]
                for t in EVAL_STEPS:
                    if t < n:
                        y_by_t[t].append(1 if (tau is not None and t >= tau) else 0)
                        p_by_t[t].append(float(logits[b, t]))
    tw = ts = 0.0
    per = {}
    for t in EVAL_STEPS:
        yt = np.asarray(y_by_t[t])
        pt = np.asarray(p_by_t[t])
        if len(np.unique(yt)) < 2:
            continue
        a = roc_auc_score(yt, pt)
        per[t] = a
        tw += len(yt)
        ts += a * len(yt)
    return ts / max(1.0, tw), per


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device={device} (threads={torch.get_num_threads()})")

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
    n_series = len(starts)

    seqs, ctxs, taus = [], [], []
    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]
        pr = pers[s:e]
        sq, cx = extract_v71_sequence_20(v[pr == 1], v[pr == 2])
        seqs.append(sq)
        ctxs.append(cx)
        taus.append(tau_map.get(sid))
        if (idx + 1) % 2500 == 0:
            print(f"  Extracted 20-dim seq {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    rng = np.random.RandomState(42)
    perm = rng.permutation(n_series)
    tr_idx = sorted(perm[:8000].tolist(), key=lambda i: len(seqs[i]))
    va_idx = sorted(perm[8000:].tolist(), key=lambda i: len(seqs[i]))

    def make_batch(idxs):
        max_len = max(len(seqs[i]) for i in idxs)
        B = len(idxs)
        S = np.zeros((B, max_len, 20), dtype=np.float32)
        C = np.stack([ctxs[i] for i in idxs], axis=0)
        Y = np.zeros((B, max_len), dtype=np.float32)
        M = np.zeros((B, max_len), dtype=np.float32)
        for b, i in enumerate(idxs):
            n = len(seqs[i])
            S[b, :n] = seqs[i]
            M[b, :n] = 1.0
            if taus[i] is not None and 0 <= taus[i] < n:
                Y[b, taus[i] : n] = 1.0
        return (
            torch.from_numpy(S).to(device),
            torch.from_numpy(C).to(device),
            torch.from_numpy(Y).to(device),
            torch.from_numpy(M).to(device),
        )

    torch.manual_seed(42)
    model = CausalFiLMConvCUSUMGRU(in_dim=20, ctx_dim=12, hidden_dim=80, n_cusum=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc = 0.0
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        batches = [tr_idx[s : s + 64] for s in range(0, len(tr_idx), 64)]
        rng.shuffle(batches)
        tot_loss = 0.0
        for b_idx in batches:
            S, C, Y, M = make_batch(b_idx)
            logits = model(S, C)
            bce = (F.binary_cross_entropy_with_logits(logits, Y, reduction="none") * M).sum() / M.sum().clamp_min(1.0)
            rl = ts_auc_loss(logits, Y, M, n_steps=48)
            loss = 0.25 * bce + 0.75 * rl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        if ep in (4, 8, 12, 16):
            auc, per = eval_holdout(model, seqs, ctxs, taus, va_idx, device)
            best_auc = max(best_auc, auc)
            print(
                f"Epoch {ep:2d}/{epochs} | loss={tot_loss/len(batches):.4f} | "
                f"Val TS-AUC={auc*100:.4f}% (best={best_auc*100:.4f}%) | {time.time()-ep_t0:.1f}s\n"
                f"   horizons: t10={per[10]*100:.2f} t50={per[50]*100:.2f} t100={per[100]*100:.2f} "
                f"t200={per[200]*100:.2f} t400={per[400]*100:.2f} t650={per[650]*100:.2f} t950={per[950]*100:.2f}"
            )
        else:
            print(f"Epoch {ep:2d}/{epochs} | loss={tot_loss/len(batches):.4f} | {time.time()-ep_t0:.1f}s")


if __name__ == "__main__":
    main()
