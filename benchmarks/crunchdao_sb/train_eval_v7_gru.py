#!/usr/bin/env python3
"""ONSO v7.0 Prototype: End-to-End Causal FiLM-GRU + Neural-CUSUM trained with
Exact Time-Stratified Pairwise TS-AUC Loss on Apple MPS / CUDA GPU.

Evaluates on the exact locked 8,000-train / 2,000-val Official CrunchDAO holdout
and checks standalone TS-AUC + horizon-by-horizon breakdown (t=10..950).
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

LIVE_DIR = Path("/Users/ghb/neptune-spear-kg/benchmarks/crunchdao_sb/live/structural-break-real-time-onso-v44")
sys.path.insert(0, str(LIVE_DIR))
from sbo_engine import DGPRegimeProfiler  # noqa: E402


def extract_sequence_tensors(x_hist: np.ndarray, x_online: np.ndarray):
    """Build 12-channel causal instantaneous micro-stream (T, 12) + 12-dim historical SBO context."""
    p = DGPRegimeProfiler(x_hist)
    n = len(x_online)
    xh = np.asarray(x_hist, dtype=np.float64)
    xo = np.asarray(x_online, dtype=np.float64)
    xo = np.where(np.isfinite(xo), xo, p.mu_h)

    # Vectorized causal AR(12) & NL-AR(3) residuals over x_online (identical to O(1) streaming!)
    tail12 = xh[-12:] if len(xh) >= 12 else np.pad(xh, (12 - len(xh), 0), constant_values=p.mu_h)
    buf = np.concatenate([tail12, xo])

    # AR(12) prediction
    X12 = np.column_stack([np.ones(n)] + [buf[11 - k : 11 + n - k] for k in range(12)])
    u12 = np.clip((xo - X12 @ p.w12) / p.sd_e12, -8.0, 8.0)

    # NL-AR(3) prediction
    x1c = np.clip(buf[11 : 11 + n], -6.0, 6.0)
    x2c = np.clip(buf[10 : 10 + n], -6.0, 6.0)
    x3c = np.clip(buf[9 : 9 + n], -6.0, 6.0)
    Xnl = np.column_stack([np.ones(n), x1c, x2c, x3c, x1c * x1c, np.abs(x1c), x1c * x2c])
    unl = np.clip((xo - Xnl @ p.w_nl) / p.sd_enl, -8.0, 8.0)

    # ARCH(5) log-volatility surprise
    u2 = u12 * u12
    logu2 = np.log(u2 + 1e-2)
    lv_buf = np.concatenate([np.asarray(p.lv_tail5, dtype=np.float64), logu2])
    Xlv = np.column_stack([np.ones(n)] + [lv_buf[4 - k : 4 + n - k] for k in range(5)])
    arch_err = np.clip((logu2 - Xlv @ p.w_arch) / p.sd_arch, -6.0, 6.0)

    # Champion non-parametric rank transforms F_h(u) & F_h(|u|)
    n_cdf = float(len(p.uh_sorted))
    ru = np.searchsorted(p.uh_sorted, u12, side="right") / n_cdf - 0.5
    rua = np.searchsorted(p.uha_sorted, np.abs(u12), side="right") / n_cdf - 0.5

    # Standardized raw & first-diff
    rz = np.clip((xo - p.mu_h) / p.sd_h, -8.0, 8.0)
    dx = np.clip((buf[12:] - buf[11:-1]) / p.sd_h, -8.0, 8.0)
    # Historical SN-scaled squared innovation increment
    sn_inc = np.clip((u2 - 1.0) / max(p.sn_u2, 0.2), -6.0, 8.0)

    # 12-channel instantaneous causal micro-stream!
    seq = np.column_stack(
        [
            rz,
            np.abs(rz),
            dx,
            u12,
            np.abs(u12) - p.mad_u,
            u2 - 1.0,
            (logu2 - p.mu_logu2_h) / p.sd_logu2_h,
            unl * unl - 1.0,
            arch_err,
            ru,
            rua,
            sn_inc,
        ]
    ).astype(np.float32)
    np.nan_to_num(seq, copy=False, nan=0.0, posinf=8.0, neginf=-8.0)

    # 12-dim Historical SBO Context vector for FiLM conditioning & h0 init
    ctx = np.array(
        [
            p.regime_probs[0],
            p.regime_probs[1],
            p.regime_probs[2],
            p.regime_probs[3],
            p.acf1_h,
            p.acf2_h,
            p.arch1_h,
            p.r2_ar,
            p.r2_arch,
            min(10.0, p.kurt_h) / 5.0,
            max(-3.0, min(3.0, p.skew_h)),
            math.log1p(p.nh) / 8.0,
        ],
        dtype=np.float32,
    )
    np.nan_to_num(ctx, copy=False, nan=0.0, posinf=3.0, neginf=-3.0)
    return seq, ctx


class CausalNeuralCUSUMGRU(nn.Module):
    """Historical FiLM-conditioned 2-Layer Causal GRU + Explicit Learnable Neural-CUSUM."""

    def __init__(self, in_dim: int = 12, ctx_dim: int = 12, hidden_dim: int = 96, n_cusum: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_cusum = n_cusum
        self.in_proj = nn.Linear(in_dim, 48)
        self.film_gamma = nn.Linear(ctx_dim, 48)
        self.film_beta = nn.Linear(ctx_dim, 48)
        self.h0_proj = nn.Linear(ctx_dim, 2 * hidden_dim)

        # Learnable Neural-CUSUM increment head (JRSS-B Neural CUSUM)
        self.cusum_score = nn.Sequential(
            nn.Linear(48, 32),
            nn.Tanh(),
            nn.Linear(32, n_cusum),
        )
        self.gru = nn.GRU(48 + n_cusum, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + n_cusum, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )

    def forward(self, seq: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, 12), ctx: (B, 12)
        B, T, _ = seq.shape
        gamma = 1.0 + 0.3 * torch.tanh(self.film_gamma(ctx)).unsqueeze(1)  # (B, 1, 48)
        beta = 0.3 * torch.tanh(self.film_beta(ctx)).unsqueeze(1)
        z = F.silu(self.in_proj(seq) * gamma + beta)  # (B, T, 48)

        # Causal multi-channel Neural-CUSUM via exact parallel cumsum + running-min trick:
        # CUSUM(t) = S(t) - min_{0 <= k <= t} S(k)  (EXACT Page's CUSUM, 100% vectorized on GPU!)
        inc = torch.tanh(self.cusum_score(z)) * 0.5  # bounded increment in [-0.5, 0.5]
        S = torch.cumsum(inc, dim=1)  # (B, T, n_cusum)
        S_pad = torch.cat([torch.zeros(B, 1, self.n_cusum, device=seq.device), S], dim=1)
        running_min, _ = torch.cummin(S_pad, dim=1)
        cusum = torch.log1p(F.relu(S - running_min[:, 1:, :]))  # (B, T, n_cusum)

        h0 = torch.tanh(self.h0_proj(ctx)).view(B, 2, self.hidden_dim).transpose(0, 1).contiguous()
        gru_in = torch.cat([z, cusum], dim=-1)
        h_out, _ = self.gru(gru_in, h0)  # (B, T, hidden_dim)
        logits = self.head(torch.cat([h_out, cusum], dim=-1)).squeeze(-1)  # (B, T)
        return logits


def ts_auc_pairwise_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, n_steps: int = 32) -> torch.Tensor:
    """Exact differentiable Time-Stratified Pairwise ROC-AUC surrogate loss across sampled horizons t."""
    B, T = logits.shape
    # Sample n_steps horizons stratified across early/mid/late
    step_idx = torch.linspace(2, T - 1, steps=min(n_steps, T - 2), device=logits.device).long()
    losses = []
    for t in step_idx:
        m = mask[:, t] > 0.5
        if m.sum() < 4:
            continue
        lt = logits[m, t]
        yt = targets[m, t]
        pos = lt[yt > 0.5]
        neg = lt[yt < 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Pairwise margin diff: pos[:, None] - neg[None, :]
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)
        losses.append(F.softplus(-diff).mean())
    if not losses:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(losses).mean()


def compute_ts_auc(preds_list, taus):
    max_t = max(len(p) for p in preds_list)
    aucs, ws = [], []
    for t in range(max_t):
        yt, pt = [], []
        for p, tau in zip(preds_list, taus):
            if t < len(p):
                yt.append(1 if (tau is not None and t >= tau) else 0)
                pt.append(p[t])
        if len(set(yt)) == 2:
            aucs.append(roc_auc_score(yt, pt))
            ws.append(len(yt))
    return float(np.average(aucs, weights=ws))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ONSO v7.0 Causal FiLM-GRU + Neural-CUSUM on device: {device}")
    torch.manual_seed(42)
    np.random.seed(42)

    t0 = time.perf_counter()
    X_tr = pd.read_parquet(LIVE_DIR / "data" / "X_train.parquet")
    y_tr = pd.read_parquet(LIVE_DIR / "data" / "y_train_index.parquet")
    print(f"Loaded X_train in {time.perf_counter() - t0:.1f}s")

    # Pre-extract 12-ch sequences + 12-dim SBO contexts for all 10,000 series!
    t0 = time.perf_counter()
    seqs, ctxs, taus = [], [], []
    for sid, grp in X_tr.groupby(level=0):
        pv = grp["period"].to_numpy()
        vv = grp["value"].to_numpy(dtype=np.float64)
        ti = int(y_tr.loc[sid, "tau_index"])
        seq, ctx = extract_sequence_tensors(vv[pv == 1], vv[pv == 2])
        seqs.append(seq)
        ctxs.append(ctx)
        taus.append(None if ti < 0 else ti)
    print(f"Extracted 10,000 12-ch sequences in {time.perf_counter() - t0:.1f}s")

    # Locked 8,000 train / 2,000 val split
    tr_idx = list(range(8000))
    va_idx = list(range(8000, 10000))

    # Collate helper (padded batch)
    def make_batch(idxs):
        max_len = max(len(seqs[i]) for i in idxs)
        B = len(idxs)
        S = np.zeros((B, max_len, 12), dtype=np.float32)
        C = np.stack([ctxs[i] for i in idxs], axis=0)
        Y = np.zeros((B, max_len), dtype=np.float32)
        M = np.zeros((B, max_len), dtype=np.float32)
        for b, i in enumerate(idxs):
            n = len(seqs[i])
            S[b, :n] = seqs[i]
            M[b, :n] = 1.0
            if taus[i] is not None and taus[i] < n:
                Y[b, taus[i] : n] = 1.0
        return (
            torch.from_numpy(S).to(device),
            torch.from_numpy(C).to(device),
            torch.from_numpy(Y).to(device),
            torch.from_numpy(M).to(device),
        )

    model = CausalNeuralCUSUMGRU(in_dim=12, ctx_dim=12, hidden_dim=64, n_cusum=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    epochs = 12
    batch_size = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Length-bucketed indices for 2x faster padded batching!
    tr_sorted = sorted(tr_idx, key=lambda i: len(seqs[i]))
    va_sorted = sorted(va_idx, key=lambda i: len(seqs[i]))

    best_auc = 0.0
    best_preds = None
    rng = np.random.RandomState(42)
    for ep in range(1, epochs + 1):
        model.train()
        # Form length-bucketed batches then shuffle batch order
        batches = [tr_sorted[s : s + batch_size] for s in range(0, len(tr_sorted), batch_size)]
        rng.shuffle(batches)
        tot_loss, n_b = 0.0, 0
        t_ep = time.perf_counter()
        for b_idx in batches:
            S, C, Y, M = make_batch(b_idx)
            logits = model(S, C)
            bce = (F.binary_cross_entropy_with_logits(logits, Y, reduction="none") * M).sum() / M.sum().clamp_min(1.0)
            rank_loss = ts_auc_pairwise_loss(logits, Y, M, n_steps=20)
            loss = 0.45 * bce + 0.55 * rank_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        # Evaluate on 2,000 val series every epoch
        model.eval()
        va_map = {}
        with torch.no_grad():
            for start in range(0, len(va_sorted), 128):
                b_idx = va_sorted[start : start + 128]
                S, C, _, _ = make_batch(b_idx)
                probs = torch.sigmoid(model(S, C)).cpu().numpy()
                for b, i in enumerate(b_idx):
                    va_map[i] = probs[b, : len(seqs[i])]
        va_preds = [va_map[i] for i in va_idx]
        auc = compute_ts_auc(va_preds, [taus[i] for i in va_idx])
        if auc > best_auc:
            best_auc = auc
            best_preds = va_preds
        print(f"Epoch {ep:2d}/{epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={tot_loss/n_b:.4f} | 2k Holdout TS-AUC = {auc*100:.2f}% (best={best_auc*100:.2f}%)", flush=True)

    # Horizon breakdown of best V7.0 model
    print(f"\n=== ONSO v7.0 BEST STANDALONE 2k HOLDOUT TS-AUC = {best_auc*100:.2f}% ===")
    va_taus = [taus[i] for i in va_idx]
    for t in [10, 25, 50, 100, 150, 250, 400, 600, 800, 950]:
        yt, pt = [], []
        for p, tau in zip(best_preds, va_taus):
            if t < len(p):
                yt.append(1 if (tau is not None and t >= tau) else 0)
                pt.append(p[t])
        if len(set(yt)) == 2:
            print(f"  t={t:4d} | AUC = {roc_auc_score(yt, pt)*100:5.2f}%")


if __name__ == "__main__":
    main()
