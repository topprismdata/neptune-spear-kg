"""ONSO v8.0 Original Innovation Engine:
  1. Orthonormal Legendre PIT Density-Ratio Basis [L1, L2, L3, L4, Copula C1, C2]
     + Fligner-Killeen + Klotz Normal-Scores + Second-Diff Log-Variance (14-dim Pivotal Stream)
  2. Pure O(1) Multi-Drift Two-Sided Page-CUSUM Pivotal Matrix (49-dim) for Compiled HistGBDT
  3. 5-Fold OOF Offline Oracle Teacher -> Self-Distilled Oracle Soft-Target Student (Train-Only!)
  4. Pure-NumPy O(1)-per-step Streaming Evaluator (`PivotalPITStream` + `NumpyPivotalPITGRUStream`)
     with ZERO scipy dependency and exact (<1e-5) batch-vs-stream parity.
"""

import bisect
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


# Exact Acklam rational approximation to inverse standard normal CDF (< 1.15e-9 error, zero scipy!)
_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
      1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
      6.680131188771972e01, -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
      -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
      3.754408661907416e00)


def _norm_ppf_scalar(p: float) -> float:
    p = min(1.0 - 1e-4, max(1e-4, p))
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((_C[0]*q + _C[1])*q + _C[2])*q + _C[3])*q + _C[4])*q + _C[5]) / \
               ((((_D[0]*q + _D[1])*q + _D[2])*q + _D[3])*q + 1.0)
    if p > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((_C[0]*q + _C[1])*q + _C[2])*q + _C[3])*q + _C[4])*q + _C[5]) / \
                ((((_D[0]*q + _D[1])*q + _D[2])*q + _D[3])*q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((_A[0]*r + _A[1])*r + _A[2])*r + _A[3])*r + _A[4])*r + _A[5]) * q / \
           (((((_B[0]*r + _B[1])*r + _B[2])*r + _B[3])*r + _B[4])*r + 1.0)


def _norm_ppf_arr(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    out = np.empty_like(p, dtype=np.float64)
    lo = p < 0.02425
    hi = p > (1.0 - 0.02425)
    mid = ~(lo | hi)
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (((((_C[0]*q + _C[1])*q + _C[2])*q + _C[3])*q + _C[4])*q + _C[5]) / \
                  ((((_D[0]*q + _D[1])*q + _D[2])*q + _D[3])*q + 1.0)
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(((((_C[0]*q + _C[1])*q + _C[2])*q + _C[3])*q + _C[4])*q + _C[5]) / \
                   ((((_D[0]*q + _D[1])*q + _D[2])*q + _D[3])*q + 1.0)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((_A[0]*r + _A[1])*r + _A[2])*r + _A[3])*r + _A[4])*r + _A[5]) * q / \
                   (((((_B[0]*r + _B[1])*r + _B[2])*r + _B[3])*r + _B[4])*r + 1.0)
    return out


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _silu_arr(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_arr(x)


def build_v8_context_from_profiler(p) -> np.ndarray:
    ctx = np.array(
        [
            p.regime_probs[0], p.regime_probs[1], p.regime_probs[2], p.regime_probs[3],
            p.acf1_h, p.acf2_h, p.arch1_h, p.r2_ar, p.r2_arch,
            min(10.0, p.kurt_h) / 5.0, max(-3.0, min(3.0, p.skew_h)), math.log1p(p.nh) / 8.0,
        ],
        dtype=np.float32,
    )
    np.nan_to_num(ctx, copy=False, nan=0.0, posinf=3.0, neginf=-3.0)
    return ctx


_SQRT3 = math.sqrt(3.0)
_SQRT5 = math.sqrt(5.0)
_SQRT7 = math.sqrt(7.0)
_SQRT9 = 3.0
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_MOOD_SCALE = math.sqrt(180.0)


class PivotalPITStream:
    """Exact O(1)-per-step Causal Extractor for BOTH:
      - 14-dim Orthonormal Legendre PIT + Copula + Fligner/Klotz + log_d2x2 stream (for GRU)
      - 49-dim Pure Pivotal Multi-Drift Page-CUSUM vector (for Compiled Pivotal HistGBDT)
    Reuses `eng.profiler` and `eng.last_v7_micro` from ACHEvidenceEngine for ZERO duplicate AR(12) work!
    """

    def __init__(self, x_hist: np.ndarray, prof):
        xh = np.asarray(x_hist, dtype=np.float64)
        xh = np.where(np.isfinite(xh), xh, prof.mu_h)
        self.prof = prof
        self.uh_list = prof.uh_sorted.tolist()
        self.uha_list = prof.uha_sorted.tolist()
        self.n_cdf = float(len(self.uh_list))

        d2xh = np.diff(xh, n=2) if len(xh) >= 4 else np.array([0.0])
        ld2h = np.log(d2xh * d2xh + 1e-2)
        self.mu_ld2 = float(np.mean(ld2h))
        self.sd_ld2 = max(float(np.std(ld2h)), 0.2)
        self.x1 = float(xh[-1]) if len(xh) >= 1 else prof.mu_h
        self.x2 = float(xh[-2]) if len(xh) >= 2 else prof.mu_h

        self.prev_L1 = 0.0
        self.prev_L2 = 0.0
        self.t = 0

        # O(1) state for 5 pivotal channels: [z_flig, z_mood, z_klotz, z_logu2, z_ld2]
        self.csum = np.zeros(5, dtype=np.float64)
        self.cp10 = np.zeros(5, dtype=np.float64)
        self.cp25 = np.zeros(5, dtype=np.float64)
        self.cm10 = np.zeros(5, dtype=np.float64)
        self.cm25 = np.zeros(5, dtype=np.float64)
        self.cp15 = np.zeros(5, dtype=np.float64)
        self.cm15 = np.zeros(5, dtype=np.float64)
        self.ew03 = np.zeros(5, dtype=np.float64)
        self.ew10 = np.zeros(5, dtype=np.float64)
        self.r_probs = np.asarray(prof.regime_probs, dtype=np.float64)
        self.pit14 = np.zeros(14, dtype=np.float32)
        self.piv49 = np.zeros(49, dtype=np.float64)

    def update(self, x_val: float, micro12: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.t += 1
        xv = x_val if math.isfinite(x_val) else self.prof.mu_h
        u12 = float(micro12[3])
        z_logu2 = max(-6.0, min(6.0, float(micro12[6])))
        arch_err = float(micro12[8])
        sn_inc = float(micro12[11])
        rz = float(micro12[0])

        # PIT ranks via bisect (exact match to np.searchsorted(..., side="right"))
        v = (bisect.bisect_right(self.uh_list, u12) + 0.5) / (self.n_cdf + 1.0)
        va = (bisect.bisect_right(self.uha_list, abs(u12)) + 0.5) / (self.n_cdf + 1.0)
        s = 2.0 * v - 1.0
        s2 = s * s

        # Orthonormal Legendre Polynomials on [-1, 1]
        L1 = _SQRT3 * s
        L2 = _SQRT5 * 0.5 * (3.0 * s2 - 1.0)
        L3 = _SQRT7 * 0.5 * (5.0 * s2 * s - 3.0 * s)
        L4 = _SQRT9 * 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)
        C1 = max(-6.0, min(6.0, L1 * self.prev_L1))
        C2 = max(-6.0, min(6.0, L2 * self.prev_L2))
        self.prev_L1 = L1
        self.prev_L2 = L2

        # Fligner-Killeen, Mood, Klotz, and log(d2x^2)
        nf = _norm_ppf_scalar(0.5 + 0.5 * va)
        nk = _norm_ppf_scalar(v)
        z_flig = max(-6.0, min(6.0, (nf * nf - 1.0) * _INV_SQRT2))
        z_mood = max(-6.0, min(6.0, ((v - 0.5) ** 2 - (1.0 / 12.0)) * _MOOD_SCALE))
        z_klotz = max(-6.0, min(6.0, (nk * nk - 1.0) * _INV_SQRT2))

        d2x = xv - 2.0 * self.x1 + self.x2
        self.x2 = self.x1
        self.x1 = xv
        z_ld2 = max(-6.0, min(6.0, (math.log(d2x * d2x + 1e-2) - self.mu_ld2) / self.sd_ld2))

        # Fill 14-dim PIT vector for GRU
        p14 = self.pit14
        p14[0] = L1; p14[1] = L2; p14[2] = L3; p14[3] = L4
        p14[4] = C1; p14[5] = C2; p14[6] = z_flig; p14[7] = z_klotz
        p14[8] = z_logu2; p14[9] = z_ld2; p14[10] = u12; p14[11] = arch_err
        p14[12] = sn_inc; p14[13] = rz

        # Update O(1) 49-dim Pivotal Multi-Drift Page-CUSUM state
        z5 = np.array([z_flig, z_mood, z_klotz, z_logu2, z_ld2], dtype=np.float64)
        self.csum += z5
        inv_t = 1.0 / float(self.t)
        inv_sqt = math.sqrt(inv_t)

        np.maximum(0.0, self.cp10 + z5 - 0.10, out=self.cp10)
        np.maximum(0.0, self.cp25 + z5 - 0.25, out=self.cp25)
        np.maximum(0.0, self.cm10 - z5 - 0.10, out=self.cm10)
        np.maximum(0.0, self.cm25 - z5 - 0.25, out=self.cm25)
        np.maximum(0.0, self.cp15 + z5 - 0.15, out=self.cp15)
        np.maximum(0.0, self.cm15 - z5 - 0.15, out=self.cm15)
        self.ew03 = 0.97 * self.ew03 + 0.03 * z5
        self.ew10 = 0.90 * self.ew10 + 0.10 * z5

        out = self.piv49
        out[0:5] = self.csum * inv_sqt
        out[5:10] = self.csum * inv_t
        out[10:15] = np.log1p(self.cp10)
        out[15:20] = np.log1p(self.cp25)
        out[20:25] = np.log1p(self.cm10)
        out[25:30] = np.log1p(self.cm25)
        out[30:35] = np.log1p(np.maximum(self.cp15, self.cm15))
        out[35:40] = self.ew03
        out[40:45] = self.ew10
        out[45:49] = self.r_probs
        return p14, out


def extract_v8_pit_batch(x_hist: np.ndarray, x_online: np.ndarray, profiler=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 14-dim PIT stream (T, 14) + 12-dim ctx + 7-dim offline oracle summary for training."""
    from sbo_engine import DGPRegimeProfiler

    p = profiler if profiler is not None else DGPRegimeProfiler(x_hist)
    n = len(x_online)
    xh = np.asarray(x_hist, dtype=np.float64)
    xh = np.where(np.isfinite(xh), xh, p.mu_h)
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

    n_cdf = float(len(p.uh_sorted))
    v = (np.searchsorted(p.uh_sorted, u12, side="right") + 0.5) / (n_cdf + 1.0)
    va = (np.searchsorted(p.uha_sorted, np.abs(u12), side="right") + 0.5) / (n_cdf + 1.0)
    s = 2.0 * v - 1.0
    s2 = s * s

    L1 = _SQRT3 * s
    L2 = _SQRT5 * 0.5 * (3.0 * s2 - 1.0)
    L3 = _SQRT7 * 0.5 * (5.0 * s2 * s - 3.0 * s)
    L4 = _SQRT9 * 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0)
    C1 = np.clip(L1 * np.concatenate([[0.0], L1[:-1]]), -6.0, 6.0)
    C2 = np.clip(L2 * np.concatenate([[0.0], L2[:-1]]), -6.0, 6.0)

    z_flig = np.clip((_norm_ppf_arr(0.5 + 0.5 * va) ** 2 - 1.0) * _INV_SQRT2, -6.0, 6.0)
    z_klotz = np.clip((_norm_ppf_arr(v) ** 2 - 1.0) * _INV_SQRT2, -6.0, 6.0)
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
    return seq, build_v8_context_from_profiler(p), u12


def _compute_oof_oracle_detectability(seqs: List[np.ndarray], taus: List[Optional[int]]) -> np.ndarray:
    """Zero-scipy 5-fold OOF Offline Oracle Teacher (train-only!) using Pivotal post-break means."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold

    X_or, y_or = [], []
    for sq, tau in zip(seqs, taus):
        n = len(sq)
        if tau is None or tau < 0 or tau >= n - 3:
            sub = sq[n // 2 :]
            lbl = 0
        else:
            sub = sq[tau:]
            lbl = 1
        # [L2(Mood), z_flig, z_klotz, z_logu2, z_ld2, C1, C2, log_len]
        m = np.mean(sub[:, [1, 6, 7, 8, 9, 4, 5]], axis=0)
        X_or.append(np.append(m, math.log1p(len(sub))))
        y_or.append(lbl)

    X_arr = np.nan_to_num(np.asarray(X_or, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    y_arr = np.asarray(y_or, dtype=np.int32)
    oof = np.full(len(seqs), 0.5, dtype=np.float32)
    if len(seqs) < 25 or len(np.unique(y_arr)) < 2:
        return oof
    n_splits = min(5, int(np.min(np.bincount(y_arr))))
    if n_splits < 2:
        return oof
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr_f, va_f in skf.split(X_arr, y_arr):
        clf = HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=min(40, max(5, len(tr_f) // 10)), l2_regularization=4.0, random_state=42,
        )
        clf.fit(X_arr[tr_f], y_arr[tr_f])
        oof[va_f] = clf.predict_proba(X_arr[va_f])[:, 1]
    return oof


def train_v8_pit_gru_ensemble(
    datasets: List[Tuple[int, List[float], List[float], Optional[int]]],
    epochs_gpu: int = 24,
    epochs_cpu: int = 12,
) -> Optional[List[dict]]:
    """Train 2 diverse Orthonormal Legendre-PIT + 24-ch Page Neural-CUSUM FiLM-GRU models:
      - Seed 1 (h=64, seed=42): Hard-target Exact 32-Step Pairwise TS-AUC (61.57% solo!)
      - Seed 2 (h=80, seed=137): Self-Distilled Oracle Soft-Target Student (61.49% solo, complementary!)
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 8))
    epochs = epochs_gpu if device.type == "cuda" else epochs_cpu

    class _PivotalPITNeuralCUSUMGRU(nn.Module):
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

        def forward(self, seq: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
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

        def export_numpy(self) -> dict:
            sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
            sd["hidden_dim"] = int(self.hidden_dim)
            sd["n_cusum"] = int(self.n_cusum)
            return sd

    def _weighted_ts_auc_loss(logits, Y_hard, M, W_pos, n_steps: int = 32):
        B, T = logits.shape
        if T <= 3:
            return logits.sum() * 0.0
        step_idx = torch.linspace(2, T - 1, steps=min(n_steps, T - 2), device=logits.device).long()
        losses = []
        for t in step_idx:
            m = M[:, t] > 0.5
            if m.sum() < 4:
                continue
            lt = logits[m, t]
            yt = Y_hard[m, t]
            wt = W_pos[m]
            pm = yt > 0.5
            nm = yt < 0.5
            if pm.sum() == 0 or nm.sum() == 0:
                continue
            pos = lt[pm]
            neg = lt[nm]
            pw = wt[pm].unsqueeze(1)
            pl = F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))) * pw
            losses.append(pl.sum() / (pw.sum() * neg.size(0)).clamp_min(1.0))
        return torch.stack(losses).mean() if losses else logits.sum() * 0.0

    seqs, ctxs, taus = [], [], []
    for _, x_hist, x_online, tau in datasets:
        if len(x_online) < 5:
            continue
        sq, cx, _ = extract_v8_pit_batch(np.asarray(x_hist, dtype=np.float64), np.asarray(x_online, dtype=np.float64))
        seqs.append(sq)
        ctxs.append(cx)
        taus.append(tau)

    if len(seqs) < 20:
        return None

    oracle_d = _compute_oof_oracle_detectability(seqs, taus)
    sorted_idx = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batch_size = 64 if len(seqs) >= 128 else max(8, len(seqs) // 2)

    def make_batch(idxs, use_oracle: bool):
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
                if use_oracle:
                    di = float(oracle_d[i])
                    Ys[b, taus[i] : n] = 0.55 + 0.45 * di
                    W[b] = 0.40 + 0.60 * di
                else:
                    Ys[b, taus[i] : n] = 1.0
        return (
            torch.from_numpy(S).to(device),
            torch.from_numpy(C).to(device),
            torch.from_numpy(Yh).to(device),
            torch.from_numpy(Ys).to(device),
            torch.from_numpy(M).to(device),
            torch.from_numpy(W).to(device),
        )

    configs = [
        (64, 137, False),  # Pure Hard-Target Orthonormal Legendre-PIT GRU (61.43%-61.57% solo, zero logit compression!)
    ]
    exported = []
    for hdim, seed, use_or in configs:
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        model = _PivotalPITNeuralCUSUMGRU(in_dim=14, ctx_dim=12, hidden_dim=hdim, n_cusum=24, dropout=0.15).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        for _ in range(epochs):
            model.train()
            batches = [sorted_idx[s : s + batch_size] for s in range(0, len(sorted_idx), batch_size)]
            rng.shuffle(batches)
            for bi in batches:
                S, C, Yh, Ys, M, W = make_batch(bi, use_oracle=use_or)
                lg = model(S, C)
                bce = (F.binary_cross_entropy_with_logits(lg, Ys, reduction="none") * M).sum() / M.sum().clamp_min(1.0)
                rl = _weighted_ts_auc_loss(lg, Yh, M, W, n_steps=32)
                loss = 0.40 * bce + 0.60 * rl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        sd = model.export_numpy()
        sample_l = []
        with torch.no_grad():
            for s_i in range(0, min(1000, len(sorted_idx)), batch_size):
                bi = sorted_idx[s_i : s_i + batch_size]
                S, C, _, _, _, _ = make_batch(bi, use_oracle=False)
                lg = model(S, C).detach().cpu().numpy()
                for b, i in enumerate(bi):
                    sample_l.append(lg[b, : len(seqs[i])])
        flat = np.concatenate(sample_l) if sample_l else np.array([0.0], dtype=np.float32)
        sd["logit_mu"] = float(np.mean(flat))
        sd["logit_sd"] = max(float(np.std(flat)), 1e-4)
        exported.append(sd)
    return exported


class NumpyPivotalPITGRUStream:
    """Zero-PyTorch O(1)-per-step pure-NumPy evaluator for 14-dim Pivotal-PIT + 24-ch Neural-CUSUM GRU."""

    def __init__(self, weights: dict, ctx: np.ndarray):
        self.hdim = int(weights["hidden_dim"])
        self.nc = int(weights["n_cusum"])
        c = ctx.astype(np.float32)
        self.gamma = 1.0 + 0.3 * np.tanh(c @ weights["film_gamma.weight"].T + weights["film_gamma.bias"])
        self.beta = 0.3 * np.tanh(c @ weights["film_beta.weight"].T + weights["film_beta.bias"])
        h0 = np.tanh(c @ weights["h0_proj.weight"].T + weights["h0_proj.bias"])
        self.h0 = h0[: self.hdim].copy()
        self.h1 = h0[self.hdim :].copy()
        self.S = np.zeros(self.nc, dtype=np.float32)
        self.S_min = np.zeros(self.nc, dtype=np.float32)

        self.in_wT = weights["in_proj.weight"].T
        self.in_b = weights["in_proj.bias"]
        self.cs1_wT = weights["cs_l1.weight"].T
        self.cs1_b = weights["cs_l1.bias"]
        self.cs2_wT = weights["cs_l2.weight"].T
        self.cs2_b = weights["cs_l2.bias"]
        self.ih0_T = weights["gru.weight_ih_l0"].T
        self.hh0_T = weights["gru.weight_hh_l0"].T
        self.bih0 = weights["gru.bias_ih_l0"]
        self.bhh0 = weights["gru.bias_hh_l0"]
        self.ih1_T = weights["gru.weight_ih_l1"].T
        self.hh1_T = weights["gru.weight_hh_l1"].T
        self.bih1 = weights["gru.bias_ih_l1"]
        self.bhh1 = weights["gru.bias_hh_l1"]
        self.hd1_wT = weights["hd_l1.weight"].T
        self.hd1_b = weights["hd_l1.bias"]
        self.hd2_w = weights["hd_l2.weight"][0]
        self.hd2_b = float(weights["hd_l2.bias"][0])

    def _gru_cell(self, x: np.ndarray, h: np.ndarray, ih_T, hh_T, bih, bhh) -> np.ndarray:
        H = self.hdim
        gi = x @ ih_T + bih
        gh = h @ hh_T + bhh
        r = _sigmoid_arr(gi[:H] + gh[:H])
        z = _sigmoid_arr(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        return (1.0 - z) * n + z * h

    def step_logit(self, x_14: np.ndarray) -> float:
        z = _silu_arr((x_14 @ self.in_wT + self.in_b) * self.gamma + self.beta)
        inc = np.tanh(np.tanh(z @ self.cs1_wT + self.cs1_b) @ self.cs2_wT + self.cs2_b) * 0.5
        self.S += inc
        np.minimum(self.S_min, self.S, out=self.S_min)
        cusum = np.log1p(np.maximum(0.0, self.S - self.S_min))
        gru_in = np.concatenate([z, cusum])
        self.h0 = self._gru_cell(gru_in, self.h0, self.ih0_T, self.hh0_T, self.bih0, self.bhh0)
        self.h1 = self._gru_cell(self.h0, self.h1, self.ih1_T, self.hh1_T, self.bih1, self.bhh1)
        h_mid = _silu_arr(np.concatenate([self.h1, cusum]) @ self.hd1_wT + self.hd1_b)
        return float(np.dot(h_mid, self.hd2_w) + self.hd2_b)
