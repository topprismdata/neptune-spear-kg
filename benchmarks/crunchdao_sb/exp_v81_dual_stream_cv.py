#!/usr/bin/env python3
"""Controlled Experiment G (ONSO v8.1 Dual-Stream Orthogonal Sequence Fusion + Causal Monotonicity):
Locked 8,000-train / 2,000-val FULL-HORIZON official TS-AUC verification BEFORE any cloud push!
Tests:
  1. Stream A: v7.1 Parametric FiLM-GRU + 16-ch Neural-CUSUM (12-dim, h=64, 12-ep)
  2. Stream B: v8.0 Original Legendre-PIT FiLM-GRU + 24-ch Neural-CUSUM (14-dim, h=64, 12-ep, hard-target)
  3. Stream C: 3-Depth Compiled SBO+ACH HistGBDT (63-dim, d4+d5+d7)
  4. Stream D: Logit-Aligned SBO Regime-Gated MLP MoE (63-dim, exact main.py!)
  5. Z-Score Standardized Logit Blending vs raw logit blending
  6. Original Dao/Fa Law: Causal Permanent-Break Monotonicity Smoothing (EMA + Running-Max blend)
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

LIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "structural-break-real-time-onso-v44")
sys.path.insert(0, LIVE_DIR)
from sbo_engine import ACHEvidenceEngine, REGIME_NAMES
from v7_gru_engine import extract_v7_sequence_batch
from v8_pit_engine import extract_v8_pit_batch

DATA_DIR = os.path.join(LIVE_DIR, "data")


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


def _to_logit(p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class GenericCUSUMGRU(nn.Module):
    def __init__(self, in_dim, ctx_dim=12, hidden_dim=64, n_cusum=16, cs_mid=32, dropout=0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_cusum = n_cusum
        self.in_proj = nn.Linear(in_dim, 48)
        self.film_gamma = nn.Linear(ctx_dim, 48)
        self.film_beta = nn.Linear(ctx_dim, 48)
        self.h0_proj = nn.Linear(ctx_dim, 2 * hidden_dim)
        self.cs_l1 = nn.Linear(48, cs_mid)
        self.cs_l2 = nn.Linear(cs_mid, n_cusum)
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


def ts_auc_loss(logits, Y, M, n_steps=32):
    B, T = logits.shape
    step_idx = torch.linspace(2, max(2, T - 1), steps=min(n_steps, max(1, T - 2)), device=logits.device).long()
    losses = []
    for t in step_idx:
        m = M[:, t] > 0.5
        if m.sum() < 4:
            continue
        lt = logits[m, t]
        yt = Y[m, t]
        pos = lt[yt > 0.5]
        neg = lt[yt < 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        losses.append(F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def train_and_pred_gru(seqs, ctxs, taus, tr_idx, va_idx, in_dim, hdim, n_cusum, cs_mid, seed, epochs=12):
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    sorted_tr = sorted(tr_idx, key=lambda i: len(seqs[i]))
    model = GenericCUSUMGRU(in_dim=in_dim, ctx_dim=12, hidden_dim=hdim, n_cusum=n_cusum, cs_mid=cs_mid, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def make_batch(idxs):
        max_len = max(len(seqs[i]) for i in idxs)
        B = len(idxs)
        S = np.zeros((B, max_len, in_dim), dtype=np.float32)
        C = np.stack([ctxs[i] for i in idxs], axis=0)
        Y = np.zeros((B, max_len), dtype=np.float32)
        M = np.zeros((B, max_len), dtype=np.float32)
        for b, i in enumerate(idxs):
            n = len(seqs[i])
            S[b, :n] = seqs[i]
            M[b, :n] = 1.0
            if taus[i] is not None and 0 <= taus[i] < n:
                Y[b, taus[i] : n] = 1.0
        return torch.from_numpy(S), torch.from_numpy(C), torch.from_numpy(Y), torch.from_numpy(M)

    for _ in range(epochs):
        model.train()
        batches = [sorted_tr[s : s + 64] for s in range(0, len(sorted_tr), 64)]
        rng.shuffle(batches)
        for bi in batches:
            S, C, Y, M = make_batch(bi)
            lg = model(S, C)
            bce = (F.binary_cross_entropy_with_logits(lg, Y, reduction="none") * M).sum() / M.sum().clamp_min(1.0)
            rl = ts_auc_loss(lg, Y, M, n_steps=32)
            loss = 0.40 * bce + 0.60 * rl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    va_preds = []
    tr_sample_logits = []
    with torch.no_grad():
        for s in range(0, len(va_idx), 64):
            bi = va_idx[s : s + 64]
            S, C, _, _ = make_batch(bi)
            lg = model(S, C).numpy()
            for b, i in enumerate(bi):
                va_preds.append(lg[b, : len(seqs[i])].copy())
        # Compute train mean/std on 1000 train series for Z-score standardization
        for s in range(0, 1000, 64):
            bi = tr_idx[s : s + 64]
            S, C, _, _ = make_batch(bi)
            lg = model(S, C).numpy()
            for b, i in enumerate(bi):
                tr_sample_logits.append(lg[b, : len(seqs[i])])
    flat_tr = np.concatenate(tr_sample_logits)
    mu, sd = float(np.mean(flat_tr)), max(float(np.std(flat_tr)), 1e-4)
    print(f"  Trained GRU(in={in_dim}, h={hdim}, nc={n_cusum}, s={seed}) in {time.time()-t0:.1f}s | tr_mu={mu:.3f} tr_sd={sd:.3f}")
    return va_preds, mu, sd


def apply_causal_smooth(preds_list, ema_alpha=1.0, rmax_w=0.0):
    out = []
    for arr in preds_list:
        n = len(arr)
        res = np.empty(n, dtype=np.float64)
        e = float(arr[0])
        rm = e
        one_m = 1.0 - ema_alpha
        for i in range(n):
            v = float(arr[i])
            e = one_m * e + ema_alpha * v
            if e > rm:
                rm = e
            res[i] = (1.0 - rmax_w) * e + rmax_w * rm
        out.append(res)
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    print("Loading 10,000 official series...")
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

    tr_idx = list(range(8000))
    va_idx = list(range(8000, 10000))

    seqs_v7, seqs_v8, ctxs, taus = [], [], [], []
    X_tab_tr, y_tab_tr, R_tab_tr = [], [], []
    va_tab, va_rprobs = [], []

    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]; pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        tau = tau_map.get(sid)
        eng = ACHEvidenceEngine(xh)
        p = eng.profiler
        sq7, cx = extract_v7_sequence_batch(xh, xo, profiler=p)
        sq8, _, _ = extract_v8_pit_batch(xh, xo, profiler=p)
        seqs_v7.append(sq7)
        seqs_v8.append(sq8)
        ctxs.append(cx)
        taus.append(tau)

        rp = p.regime_probs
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
                f = eng.update(pt)
                if t_i in sidx:
                    X_tab_tr.append(f)
                    y_tab_tr.append(1 if (tau is not None and t_i >= tau) else 0)
                    R_tab_tr.append(rp)
        else:
            f_list = [eng.update(pt) for pt in xo]
            va_tab.append(np.nan_to_num(np.asarray(f_list, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0))
            va_rprobs.append(rp)
        if (idx + 1) % 2500 == 0:
            print(f"  Prepared {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    va_taus = [taus[i] for i in va_idx]

    # 1. Train Tabular Pillars: 3-Depth SBO HistGBDT + Logit-Aligned SBO-MLP MoE (EXACT main.py!)
    X_tr = np.nan_to_num(np.asarray(X_tab_tr, dtype=np.float64), nan=0.0, posinf=15.0, neginf=-15.0)
    y_tr = np.asarray(y_tab_tr, dtype=np.int32)
    R_tr = np.asarray(R_tab_tr, dtype=np.float64)

    h4 = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.04, max_depth=4, max_leaf_nodes=23, min_samples_leaf=50, l2_regularization=3.0, random_state=17).fit(X_tr, y_tr)
    h5 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=5, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=4.0, random_state=42).fit(X_tr, y_tr)
    h7 = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.035, max_depth=7, max_leaf_nodes=55, min_samples_leaf=80, l2_regularization=6.0, random_state=137).fit(X_tr, y_tr)

    sc = StandardScaler()
    X_sc = np.clip(sc.fit_transform(X_tr), -6.0, 6.0)
    lr = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced").fit(X_sc, y_tr)
    m1 = MLPClassifier(hidden_layer_sizes=(96, 48), activation="relu", alpha=0.06, batch_size=512, learning_rate_init=1.5e-3, max_iter=45, early_stopping=True, random_state=42).fit(X_sc, y_tr)
    m2 = MLPClassifier(hidden_layer_sizes=(64, 32), activation="tanh", alpha=0.10, batch_size=512, learning_rate_init=1.5e-3, max_iter=45, early_stopping=True, random_state=137).fit(X_sc, y_tr)
    p_g_tr = 0.45 * m1.predict_proba(X_sc)[:, 1] + 0.40 * m2.predict_proba(X_sc)[:, 1] + 0.15 * lr.predict_proba(X_sc)[:, 1]
    g_lgt_tr = _to_logit(p_g_tr)

    experts = []
    for k in range(4):
        mask = R_tr[:, k] >= 0.25
        mk = MLPClassifier(hidden_layer_sizes=(48, 24), activation="tanh", alpha=0.20, batch_size=512, learning_rate_init=1.5e-3, max_iter=45, early_stopping=True, random_state=300 + k).fit(X_sc[mask], y_tr[mask])
        lk = _to_logit(mk.predict_proba(X_sc[mask])[:, 1])
        experts.append((mk, float(np.mean(lk)), max(float(np.std(lk)), 1e-4), float(np.mean(g_lgt_tr[mask])), max(float(np.std(g_lgt_tr[mask])), 1e-4)))

    # Predict tabular logits on val + compute train mean/std
    hgb_tr_l = 0.30 * _to_logit(h4.predict_proba(X_tr[:15000])[:, 1]) + 0.40 * _to_logit(h5.predict_proba(X_tr[:15000])[:, 1]) + 0.30 * _to_logit(h7.predict_proba(X_tr[:15000])[:, 1])
    mu_hgb, sd_hgb = float(np.mean(hgb_tr_l)), max(float(np.std(hgb_tr_l)), 1e-4)
    mu_mlp, sd_mlp = float(np.mean(g_lgt_tr)), max(float(np.std(g_lgt_tr)), 1e-4)

    z_hgb_va, z_mlp_va = [], []
    for Xi, rp in zip(va_tab, va_rprobs):
        zh = 0.30 * _to_logit(h4.predict_proba(Xi)[:, 1]) + 0.40 * _to_logit(h5.predict_proba(Xi)[:, 1]) + 0.30 * _to_logit(h7.predict_proba(Xi)[:, 1])
        z_hgb_va.append(zh)
        Xis = np.clip(sc.transform(Xi), -6.0, 6.0)
        pg = 0.45 * m1.predict_proba(Xis)[:, 1] + 0.40 * m2.predict_proba(Xis)[:, 1] + 0.15 * lr.predict_proba(Xis)[:, 1]
        preg = np.zeros_like(pg)
        for k in range(4):
            wk = rp[k]
            if wk > 0.02:
                mk, muk, sdk, mug, sdg = experts[k]
                lk = _to_logit(mk.predict_proba(Xis)[:, 1])
                preg += wk * _sigmoid((lk - muk) * (sdg / sdk) + mug)
            else:
                preg += wk * pg
        z_mlp_va.append(_to_logit(0.50 * pg + 0.50 * preg))

    a_hgb, _ = compute_full_ts_auc(z_hgb_va, va_taus)
    a_mlp, _ = compute_full_ts_auc(z_mlp_va, va_taus)
    print(f"[TABULAR] 3d-HGB={a_hgb*100:.4f}% | SBO-MLP-MoE={a_mlp*100:.4f}%")

    # 2. Train Stream A (v7.1 Parametric GRU) & Stream B (v8.0 Original Legendre-PIT GRU)
    z_g7_va, mu_g7, sd_g7 = train_and_pred_gru(seqs_v7, ctxs, taus, tr_idx, va_idx, in_dim=12, hdim=64, n_cusum=16, cs_mid=32, seed=42, epochs=12)
    z_g8_va, mu_g8, sd_g8 = train_and_pred_gru(seqs_v8, ctxs, taus, tr_idx, va_idx, in_dim=14, hdim=64, n_cusum=24, cs_mid=36, seed=137, epochs=12)

    a_g7, p_g7 = compute_full_ts_auc(z_g7_va, va_taus)
    a_g8, p_g8 = compute_full_ts_auc(z_g8_va, va_taus)
    print(f"[SEQ A: Parametric GRU]   SOLO={a_g7*100:.4f}% | t10={p_g7[10]*100:.2f} t100={p_g7[100]*100:.2f} t400={p_g7[400]*100:.2f} t950={p_g7[950]*100:.2f}")
    print(f"[SEQ B: Legendre-PIT GRU] SOLO={a_g8*100:.4f}% | t10={p_g8[10]*100:.2f} t100={p_g8[100]*100:.2f} t400={p_g8[400]*100:.2f} t950={p_g8[950]*100:.2f}")

    # Correlation check!
    f7 = np.concatenate(z_g7_va); f8 = np.concatenate(z_g8_va); fh = np.concatenate(z_hgb_va)
    print(f"[CORR] ParamGRU-vs-PITGRU={np.corrcoef(f7,f8)[0,1]:.3f} | PITGRU-vs-HGB={np.corrcoef(f8,fh)[0,1]:.3f} | ParamGRU-vs-HGB={np.corrcoef(f7,fh)[0,1]:.3f}")

    # Standardize all 4 streams to unit variance (Z-score logits!)
    s7 = [(z - mu_g7) / sd_g7 for z in z_g7_va]
    s8 = [(z - mu_g8) / sd_g8 for z in z_g8_va]
    sh = [(z - mu_hgb) / sd_hgb for z in z_hgb_va]
    sm = [(z - mu_mlp) / sd_mlp for z in z_mlp_va]

    # Reference v7.1 (Parametric GRU + HGB + MLP)
    ref_v71 = [0.45 * a + 0.35 * c + 0.20 * d for a, c, d in zip(z_g7_va, z_hgb_va, z_mlp_va)]
    a_ref, p_ref = compute_full_ts_auc(ref_v71, va_taus)
    print(f"\n=== REF v7.1 (ParamGRU + 3dHGB + MoE, raw logit) ===\n  FULL TS-AUC = {a_ref*100:.4f}% | t10={p_ref[10]*100:.2f} t100={p_ref[100]*100:.2f} t400={p_ref[400]*100:.2f} t950={p_ref[950]*100:.2f}")

    print("\n=== v8.1 DUAL-STREAM Z-SCORE LOGIT BLENDS (w_pit, w_param, w_hgb, w_mlp) ===")
    best_w, best_auc, best_blend = None, 0.0, None
    for w8, w7, wh, wm in [
        (0.30, 0.20, 0.32, 0.18),
        (0.35, 0.20, 0.30, 0.15),
        (0.35, 0.25, 0.28, 0.12),
        (0.40, 0.20, 0.28, 0.12),
        (0.45, 0.15, 0.28, 0.12),
        (0.50, 0.00, 0.35, 0.15),
    ]:
        bl = [w8 * b + w7 * a + wh * c + wm * d for a, b, c, d in zip(s7, s8, sh, sm)]
        auc, per = compute_full_ts_auc(bl, va_taus)
        print(f"  ({w8:.2f}/{w7:.2f}/{wh:.2f}/{wm:.2f}) -> FULL TS-AUC = {auc*100:.4f}% | t10={per[10]*100:.2f} t100={per[100]*100:.2f} t400={per[400]*100:.2f} t950={per[950]*100:.2f}")
        if auc > best_auc:
            best_auc, best_w, best_blend = auc, (w8, w7, wh, wm), bl

    print(f"\n=== CAUSAL PERMANENT-BREAK MONOTONICITY SMOOTHING ON BEST BLEND {best_w} ===")
    for ea, rmw in [(1.0, 0.0), (0.35, 0.0), (0.20, 0.0), (0.10, 0.0), (0.05, 0.0), (0.20, 0.15), (0.10, 0.20), (1.0, 0.25)]:
        sm_bl = apply_causal_smooth(best_blend, ema_alpha=ea, rmax_w=rmw)
        auc, per = compute_full_ts_auc(sm_bl, va_taus)
        print(f"  ema={ea:.2f}, rmax_w={rmw:.2f} -> FULL TS-AUC = {auc*100:.4f}% | t10={per[10]*100:.2f} t100={per[100]*100:.2f} t400={per[400]*100:.2f} t950={per[950]*100:.2f}")


if __name__ == "__main__":
    main()
