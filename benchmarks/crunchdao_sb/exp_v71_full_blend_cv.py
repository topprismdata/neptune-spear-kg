#!/usr/bin/env python3
"""Controlled Experiment C (DSE v7.1 Candidate):
Apples-to-apples FULL-HORIZON official TS-AUC comparison on locked 8,000-train / 2,000-val:
  - v7.0 baseline (1-seed 10-ep GRU-64 + 2-Depth HistGBDT + SBO-MLP MoE, prob blend 40/35/25)
  - v7.1 candidate (2-seed Regularized Early-Stopped GRU-64/72 w/ dropout=0.20 + wd=5e-3
                    + 3-Depth Compiled HistGBDT d4/d6/d8 + SBO-MLP MoE + Standardized-Logit Blend)
Also benchmarks 1-core pure-NumPy streaming speed with OPENBLAS_NUM_THREADS=1!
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
from v7_gru_engine import (
    NumpyCausalGRUStream,
    build_v7_context_from_profiler,
    extract_v7_sequence_batch,
)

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


class RegCausalNeuralCUSUMGRU(nn.Module):
    """Regularized v7.1 Causal FiLM-GRU + Page Neural-CUSUM with dropout (eval parity exact!)."""

    def __init__(self, in_dim=12, ctx_dim=12, hidden_dim=64, n_cusum=16, dropout=0.20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_cusum = n_cusum
        self.in_proj = nn.Linear(in_dim, 48)
        self.film_gamma = nn.Linear(ctx_dim, 48)
        self.film_beta = nn.Linear(ctx_dim, 48)
        self.h0_proj = nn.Linear(ctx_dim, 2 * hidden_dim)
        self.cs_l1 = nn.Linear(48, 32)
        self.cs_l2 = nn.Linear(32, n_cusum)
        self.gru = nn.GRU(48 + n_cusum, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.hd_l1 = nn.Linear(hidden_dim + n_cusum, 48)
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
        h_mid = self.drop(F.silu(self.hd_l1(torch.cat([h_out, cusum], dim=-1))))
        return self.hd_l2(h_mid).squeeze(-1)

    def export_numpy(self):
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        sd["hidden_dim"] = int(self.hidden_dim)
        sd["n_cusum"] = int(self.n_cusum)
        return sd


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
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def train_early_stopped_gru(seqs, ctxs, taus, tr_idx, hdim, seed, dropout=0.20, wd=5e-3, max_epochs=12):
    """Train with 10% series-level internal validation early stopping on exact TS-AUC!"""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(tr_idx)
    n_es = max(400, len(perm) // 10)
    es_idx = sorted(perm[:n_es].tolist(), key=lambda i: len(seqs[i]))
    fit_idx = sorted(perm[n_es:].tolist(), key=lambda i: len(seqs[i]))

    torch.manual_seed(seed)
    model = RegCausalNeuralCUSUMGRU(in_dim=12, ctx_dim=12, hidden_dim=hdim, n_cusum=16, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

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
            if taus[i] is not None and 0 <= taus[i] < n:
                Y[b, taus[i] : n] = 1.0
        return torch.from_numpy(S), torch.from_numpy(C), torch.from_numpy(Y), torch.from_numpy(M)

    def eval_es():
        model.eval()
        preds, ts = [], []
        with torch.no_grad():
            for s in range(0, len(es_idx), 64):
                bi = es_idx[s : s + 64]
                S, C, _, _ = make_batch(bi)
                lg = model(S, C).numpy()
                for b, i in enumerate(bi):
                    preds.append(lg[b, : len(seqs[i])])
                    ts.append(taus[i])
        auc, _ = compute_full_ts_auc(preds, ts)
        return auc

    best_auc = -1.0
    best_state = None
    for ep in range(1, max_epochs + 1):
        model.train()
        batches = [fit_idx[s : s + 64] for s in range(0, len(fit_idx), 64)]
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
        if ep >= 6 and ep % 2 == 0:
            es_auc = eval_es()
            if es_auc > best_auc:
                best_auc = es_auc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_auc


def predict_gru_logits(model, seqs, ctxs, idxs):
    model.eval()
    out = {}
    with torch.no_grad():
        for s in range(0, len(idxs), 64):
            bi = idxs[s : s + 64]
            max_len = max(len(seqs[i]) for i in bi)
            B = len(bi)
            S = np.zeros((B, max_len, 12), dtype=np.float32)
            C = np.stack([ctxs[i] for i in bi], axis=0)
            for b, i in enumerate(bi):
                S[b, : len(seqs[i])] = seqs[i]
            lg = model(torch.from_numpy(S), torch.from_numpy(C)).numpy()
            for b, i in enumerate(bi):
                out[i] = lg[b, : len(seqs[i])].copy()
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

    # Locked 8,000 train / 2,000 val split (exact same range(8000)/range(8000,10000) as train_eval_v7_gru.py!)
    tr_idx = list(range(8000))
    va_idx = list(range(8000, 10000))

    seqs, ctxs, taus = [], [], []
    X_tab_tr, y_tab_tr, R_tab_tr = [], [], []
    va_tab_feats = {}
    va_rprobs = {}

    for idx in range(n_series):
        s, e = starts[idx], ends[idx]
        sid = int(ids[s])
        v = vals[s:e]
        pr = pers[s:e]
        xh, xo = v[pr == 1], v[pr == 2]
        tau = tau_map.get(sid)
        sq, cx = extract_v7_sequence_batch(xh, xo)
        seqs.append(sq)
        ctxs.append(cx)
        taus.append(tau)

        # Extract tabular features: sampled for train, ALL steps for val (for exact full-horizon blend!)
        eng = ACHEvidenceEngine(xh)
        rp = eng.profiler.regime_probs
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
            va_tab_feats[idx] = np.nan_to_num(np.asarray(f_list, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0)
            va_rprobs[idx] = rp
        if (idx + 1) % 2500 == 0:
            print(f"  Prepared {idx+1}/{n_series} ({time.time()-t0:.1f}s)")

    X_tr = np.nan_to_num(np.asarray(X_tab_tr, dtype=np.float32), nan=0.0, posinf=15.0, neginf=-15.0)
    y_tr = np.asarray(y_tab_tr, dtype=np.int32)
    R_tr = np.asarray(R_tab_tr, dtype=np.float32)

    # Train 3-Depth HistGBDT (d4 + d6 + d8) + SBO-MLP MoE
    print(f"Training Tabular Pillars (n={len(y_tr)})...")
    hgb_d4 = HistGradientBoostingClassifier(max_iter=320, learning_rate=0.04, max_depth=4, max_leaf_nodes=23, min_samples_leaf=50, l2_regularization=3.0, random_state=17).fit(X_tr, y_tr)
    hgb_d5 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=5, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=4.0, random_state=42).fit(X_tr, y_tr)
    hgb_d7 = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.035, max_depth=7, max_leaf_nodes=55, min_samples_leaf=80, l2_regularization=6.0, random_state=137).fit(X_tr, y_tr)

    sc = StandardScaler()
    X_sc = np.clip(sc.fit_transform(X_tr), -6.0, 6.0)
    lr = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced").fit(X_sc, y_tr)
    m1 = MLPClassifier(hidden_layer_sizes=(96, 48), activation="relu", alpha=0.06, batch_size=512, learning_rate_init=1.5e-3, max_iter=45, early_stopping=True, random_state=42).fit(X_sc, y_tr)
    m2 = MLPClassifier(hidden_layer_sizes=(64, 32), activation="tanh", alpha=0.10, batch_size=512, learning_rate_init=1.5e-3, max_iter=45, early_stopping=True, random_state=137).fit(X_sc, y_tr)

    # Compute Tabular val logits
    hgb2_va, hgb3_va, mlp_va = {}, {}, {}
    for i in va_idx:
        Xi = va_tab_feats[i]
        p4 = hgb_d4.predict_proba(Xi)[:, 1]
        p5 = hgb_d5.predict_proba(Xi)[:, 1]
        p7 = hgb_d7.predict_proba(Xi)[:, 1]
        hgb2_va[i] = 0.55 * p5 + 0.45 * p7
        hgb3_va[i] = 0.30 * p4 + 0.40 * p5 + 0.30 * p7
        Xis = np.clip(sc.transform(Xi), -6.0, 6.0)
        mlp_va[i] = 0.45 * m1.predict_proba(Xis)[:, 1] + 0.40 * m2.predict_proba(Xis)[:, 1] + 0.15 * lr.predict_proba(Xis)[:, 1]

    va_taus = [taus[i] for i in va_idx]
    auc_hgb2, _ = compute_full_ts_auc([hgb2_va[i] for i in va_idx], va_taus)
    auc_hgb3, _ = compute_full_ts_auc([hgb3_va[i] for i in va_idx], va_taus)
    auc_mlp, _ = compute_full_ts_auc([mlp_va[i] for i in va_idx], va_taus)
    print(f"  [TABULAR] HGB-2d={auc_hgb2*100:.4f}% | HGB-3d={auc_hgb3*100:.4f}% | Global-MLP={auc_mlp*100:.4f}%")

    # Train 3-seed Regularized Early-Stopped Causal FiLM-GRU + Neural-CUSUM
    print("Training 3-Seed Regularized Early-Stopped Causal FiLM-GRU + Neural-CUSUM...")
    gru_preds_all = []
    for hdim, seed in [(64, 42), (64, 137), (72, 2026)]:
        ts0 = time.time()
        mdl, es_auc = train_early_stopped_gru(seqs, ctxs, taus, tr_idx, hdim=hdim, seed=seed, dropout=0.20, wd=5e-3, max_epochs=12)
        lg_map = predict_gru_logits(mdl, seqs, ctxs, va_idx)
        solo_auc, per = compute_full_ts_auc([lg_map[i] for i in va_idx], va_taus)
        print(f"  [GRU h={hdim} s={seed}] ES-AUC={es_auc*100:.4f}% | Val-AUC={solo_auc*100:.4f}% | {time.time()-ts0:.1f}s | t100={per[100]*100:.2f} t400={per[400]*100:.2f} t950={per[950]*100:.2f}")
        gru_preds_all.append(lg_map)

    # Compare 1-seed vs 3-seed GRU
    g1_va = {i: gru_preds_all[0][i] for i in va_idx}
    g3_va = {i: (gru_preds_all[0][i] + gru_preds_all[1][i] + gru_preds_all[2][i]) / 3.0 for i in va_idx}
    auc_g3, per_g3 = compute_full_ts_auc([g3_va[i] for i in va_idx], va_taus)
    print(f"  [GRU 3-Seed Ens] Val-AUC={auc_g3*100:.4f}% | t100={per_g3[100]*100:.2f} t400={per_g3[400]*100:.2f} t950={per_g3[950]*100:.2f}")

    # Compare v7.0 Prob Blend (1-seed) vs v7.1 Standardized-Logit Blend (3-seed + 3-depth HGB)
    b_v70 = [0.40 * _sigmoid(g1_va[i]) + 0.35 * hgb2_va[i] + 0.25 * mlp_va[i] for i in va_idx]
    auc_v70, per_v70 = compute_full_ts_auc(b_v70, va_taus)
    print(f"\n=== [v7.0 Baseline Prob Blend (1-GRU + 2d-HGB + MLP)] ===\n  FULL TS-AUC = {auc_v70*100:.4f}% | t100={per_v70[100]*100:.2f} t400={per_v70[400]*100:.2f} t950={per_v70[950]*100:.2f}")

    for wg, wh, wm in [(0.40, 0.35, 0.25), (0.50, 0.35, 0.15), (0.55, 0.30, 0.15), (0.60, 0.28, 0.12)]:
        b_prob = [wg * _sigmoid(g3_va[i]) + wh * hgb3_va[i] + wm * mlp_va[i] for i in va_idx]
        b_lgt = [wg * g3_va[i] + wh * _to_logit(hgb3_va[i]) + wm * _to_logit(mlp_va[i]) for i in va_idx]
        ap, pp = compute_full_ts_auc(b_prob, va_taus)
        al, pl = compute_full_ts_auc(b_lgt, va_taus)
        print(f"  Weights ({wg:.2f}/{wh:.2f}/{wm:.2f}) -> Prob={ap*100:.4f}% | Logit={al*100:.4f}% (t100={pl[100]*100:.2f} t400={pl[400]*100:.2f} t950={pl[950]*100:.2f})")


if __name__ == "__main__":
    main()
