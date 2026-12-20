#!/usr/bin/env python3
"""DSE v2.0 exp_v22: v2.0 (Sub #18) weight measurement on the locked 100-moon Purged CV.

Protocol (locked, same as v0.1 0.04800 reference / exp_v10):
  Fold A: train <= 667, embargo 668..672, val 673..722
  Fold B: train <= 717, embargo 718..722, val 723..772
  Metric: Mean IC over the 100 concatenated OOS moons.

Faithful reproduction of production `main.py` (ONSO-DSE v2.0):
  Pillar 1: 2-Stage TabM-UShape  (full + recent-416 bags, 55/45)
  Pillar 2: 2-Stage LightGBM     (full + recent-416 bags, 55/45)
  Pillar 3: U-Shape 2-St Ridge   (full history, alpha 160k / 30k)
  Fusion:   pnz_ens * edr_ens, POWER=1.50, clip +-10

macOS 16GB orchestration note (verified SIGSEGV trap: torch+lightgbm(n_jobs>1) in one
process): each fold runs LGBM and TabM in SEPARATE subprocesses of this same file,
so each process hosts exactly one native lib and may use all cores / MPS.

Usage:
  python3 exp_v22_100moon_purged_cv.py                # orchestrator (parent)
  python3 exp_v22_100moon_purged_cv.py --role lgbm  --fold A
  python3 exp_v22_100moon_purged_cv.py --role torch --fold A
  python3 exp_v22_100moon_purged_cv.py --role ridge --fold A
"""
import os
import sys
import time
import gc
import json
import subprocess
import argparse

import numpy as np

ROOT = "/Users/ghb/neptune-spear-kg/benchmarks/datacrunch2"
DATA_DIR = os.path.join(ROOT, "datacrunch-2-depressed-squirrel", "data")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)
PY = sys.executable

MOON_MIN = 250          # load moons >= 250 (HANDOFF instruction)
FOLDS = {"A": (667, 673, 722), "B": (717, 723, 772)}
POWER = 1.50
W_PROD = (0.55, 0.30, 0.15)
W_CAND = (0.65, 0.25, 0.10)

LGB_PARAMS = dict(
    n_estimators=320, learning_rate=0.05, num_leaves=63, max_bin=31,
    min_child_samples=200, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.5, reg_lambda=10.0, verbose=-1,
)


def load_fold(fold):
    import pandas as pd
    tr_end, va_start, va_end = FOLDS[fold]
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"),
                           filters=[("moon", ">=", MOON_MIN), ("moon", "<=", va_end)])
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"),
                           filters=[("moon", ">=", MOON_MIN), ("moon", "<=", va_end)])
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    moons = X_df["moon"].to_numpy(np.int32)
    y_all = y_df["target"].to_numpy(np.float32)
    np.nan_to_num(y_all, copy=False, nan=0.0)
    X_all = X_df[fcols].to_numpy(np.float32)
    np.nan_to_num(X_all, copy=False, nan=0.5)
    del X_df, y_df
    gc.collect()
    ix_tr = np.flatnonzero(moons <= tr_end)
    ix_rec = np.flatnonzero((moons > tr_end - 416) & (moons <= tr_end))
    ix_va = np.flatnonzero((moons >= va_start) & (moons <= va_end))
    return X_all, y_all, moons, ix_tr, ix_rec, ix_va


def pw(a, p=POWER):
    return np.sign(a) * (np.abs(a) ** p)


def moon_ics(y_true, y_pred, moons):
    ics = []
    for m in np.unique(moons):
        mk = moons == m
        yt, yp = y_true[mk], y_pred[mk]
        ics.append(0.0 if (np.std(yt) < 1e-12 or np.std(yp) < 1e-12)
                   else float(np.corrcoef(yt, yp)[0, 1]))
    return np.asarray(ics, dtype=np.float64)


def npz_path(role, fold):
    return os.path.join(OUT_DIR, f"exp_v22_{role}_fold{fold}.npz")


# ---------------------------------------------------------------- LGBM role
def role_lgbm(fold):
    import lightgbm as lgb
    t0 = time.time()
    X, y, moons, ix_tr, ix_rec, ix_va = load_fold(fold)
    nz_all = (y != 0.0).astype(np.int8)
    ix_nz_full = ix_tr[y[ix_tr] != 0]
    ix_nz_rec = ix_rec[y[ix_rec] != 0]
    X_tr, X_va = X[ix_tr], X[ix_va]

    out = {}
    for tag, ix_fit, ix_nz, seed in [("full", ix_tr, ix_nz_full, 42), ("rec", ix_rec, ix_nz_rec, 137)]:
        c = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed, n_jobs=-1)
        c.fit(X[ix_fit], nz_all[ix_fit])
        out[f"pnz_{tag}"] = c.predict_proba(X_va)[:, 1].astype(np.float32)
        r = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed, n_jobs=-1)
        r.fit(X[ix_nz], y[ix_nz])
        out[f"edr_{tag}"] = r.predict(X_va).astype(np.float32)
        del c, r
        gc.collect()
        print(f"[lgbm {fold} {tag}] done ({time.time()-t0:.0f}s)", flush=True)

    np.savez_compressed(npz_path("lgbm", fold), **out)
    print(f"[lgbm {fold}] ALL DONE in {time.time()-t0:.0f}s -> {npz_path('lgbm', fold)}", flush=True)


# ---------------------------------------------------------------- Torch role
def _dev():
    import torch
    # 2026-12-20: MPS showed a 5-6x regression on the rec-bag fits (nz 5ep + dr 10ep took
    # ~30min vs 254s for the FULL bag). CPU with 8 threads is the repo-proven fast path
    # (exp_v21 ran the same fit class in minutes with torch.set_num_threads(8), and this
    # role subprocess never hosts lightgbm, so the macOS dual-libomp SIGSEGV trap is moot).
    if os.environ.get("EXP22_DEVICE") == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(8)
    return torch.device("cpu")


def fit_tabm(X, tgt, idx, is_clf, ushape, epochs, hidden, p_in, p_h, lr, wd, bs, seed, dev):
    import torch
    import torch.nn.functional as F
    torch.nn.init.kaiming_uniform_  # noqa: ensure torch.nn fully loaded

    class BatchEnsembleLinear(torch.nn.Module):
        def __init__(self, in_f, out_f, k=16):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(out_f, in_f))
            self.bias = torch.nn.Parameter(torch.zeros(k, out_f))
            self.r = torch.nn.Parameter(torch.ones(k, in_f))
            self.s = torch.nn.Parameter(torch.ones(k, out_f))
            torch.nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
            torch.nn.init.normal_(self.r, 1.0, 0.15)
            torch.nn.init.normal_(self.s, 1.0, 0.15)

        def forward(self, x):
            return torch.nn.functional.linear(x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

    class CleanTabM(torch.nn.Module):
        def __init__(self, in_d, hidden=192, k=16, p_in=0.25, p_h=0.45):
            super().__init__()
            self.k = k
            self.in_drop = torch.nn.Dropout(p_in)
            self.l1 = torch.nn.Linear(in_d, hidden)
            self.s1 = torch.nn.Parameter(torch.ones(k, hidden))
            self.b1 = torch.nn.Parameter(torch.zeros(k, hidden))
            torch.nn.init.normal_(self.s1, 1.0, 0.15)
            self.ln1 = torch.nn.LayerNorm(hidden)
            self.drop1 = torch.nn.Dropout(p_h)
            self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
            self.ln2 = torch.nn.LayerNorm(hidden // 2)
            self.drop2 = torch.nn.Dropout(p_h)
            self.head = BatchEnsembleLinear(hidden // 2, 1, k=k)

        def forward(self, x):
            h = self.l1(self.in_drop(x)).unsqueeze(1) * self.s1.unsqueeze(0) + self.b1.unsqueeze(0)
            h = self.drop1(torch.nn.functional.silu(self.ln1(h)))
            h = self.drop2(torch.nn.functional.silu(self.ln2(self.l2(h))))
            return self.head(h).squeeze(-1)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    d_raw = X.shape[1]
    in_d = d_raw * 2 if ushape else d_raw

    def xf(t):
        xc = (t - 0.5) * 2.0
        return torch.cat([xc, xc * xc - 0.45], dim=-1) if ushape else xc

    model = CleanTabM(in_d, hidden, 16, p_in, p_h).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            xb = xf(torch.from_numpy(X[b])).to(dev)
            yb = torch.from_numpy(tgt[b]).to(dev).unsqueeze(1).expand(-1, 16)
            out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out, yb) if is_clf else F.mse_loss(out, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model, xf


def pred_tabm(model, xf, X_va, dev, is_clf):
    import torch
    model.eval()
    out = np.empty(len(X_va), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X_va), 8192):
            xb = xf(torch.from_numpy(X_va[s:s + 8192])).to(dev)
            heads = model(xb)
            if is_clf:
                heads = torch.sigmoid(heads)
            out[s:s + 8192] = heads.mean(dim=1).cpu().numpy()
    return out


def role_torch(fold):
    import torch
    t0 = time.time()
    torch.manual_seed(0)
    dev = _dev()
    print(f"[torch {fold}] device={dev}", flush=True)
    X, y, moons, ix_tr, ix_rec, ix_va = load_fold(fold)
    nz_all = (y != 0.0).astype(np.float32)
    ix_nz_full = ix_tr[y[ix_tr] != 0]
    ix_nz_rec = ix_rec[y[ix_rec] != 0]
    X_va = X[ix_va]

    out = {}
    # Production aws-cpu config: nz (ep4 full / ep5 rec, hidden 192) ; dr (ep8 full / ep10 rec, hidden 160)
    for tag, ix_fit, ix_nz, ep_nz, ep_dr, seed_nz, seed_dr in [
        ("full", ix_tr, ix_nz_full, 4, 8, 42, 137),
        ("rec", ix_rec, ix_nz_rec, 5, 10, 2026, 314),
    ]:
        m1, xf1 = fit_tabm(X, nz_all, ix_fit, True, True, ep_nz, 192, 0.25, 0.45, 6e-4, 0.05, 2048, seed_nz, dev)
        out[f"pnz_{tag}"] = np.clip(pred_tabm(m1, xf1, X_va, dev, is_clf=True), 0.0, 1.0)
        del m1
        m2, xf2 = fit_tabm(X, y, ix_nz, False, False, ep_dr, 160, 0.30, 0.50, 6e-4, 0.08, 1024, seed_dr, dev)
        out[f"edr_{tag}"] = pred_tabm(m2, xf2, X_va, dev, is_clf=False)
        del m2
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"[torch {fold} {tag}] done ({time.time()-t0:.0f}s)", flush=True)

    np.savez_compressed(npz_path("torch", fold), **out)
    print(f"[torch {fold}] ALL DONE in {time.time()-t0:.0f}s -> {npz_path('torch', fold)}", flush=True)


# ---------------------------------------------------------------- Ridge role
def role_ridge(fold):
    t0 = time.time()
    X, y, moons, ix_tr, ix_rec, ix_va = load_fold(fold)
    nz_all = (y != 0.0).astype(np.float32)
    ix_nz_full = ix_tr[y[ix_tr] != 0]
    X_tr, X_va = X[ix_tr], X[ix_va]

    def fit_rd(tgt, ix, alpha, sq):
        d = X.shape[1] * (2 if sq else 1)
        XtX = np.zeros((d, d), dtype=np.float64)
        Xty = np.zeros(d, dtype=np.float64)
        sx = np.zeros(d, dtype=np.float64)
        sy = 0.0
        for s in range(0, len(ix), 50000):
            b = ix[s:s + 50000]
            xc = (X[b] - 0.5) * 2.0
            xb = np.hstack([xc, xc * xc]) if sq else xc
            sx += xb.sum(axis=0, dtype=np.float64)
            sy += float(tgt[b].sum(dtype=np.float64))
        mux = sx / len(ix)
        muy = sy / len(ix)
        for s in range(0, len(ix), 50000):
            b = ix[s:s + 50000]
            xc = (X[b] - 0.5) * 2.0
            xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
            XtX += xb.T @ xb
            Xty += xb.T @ (tgt[b].astype(np.float64) - muy)
        XtX[np.diag_indices(d)] += alpha
        return mux, muy, np.linalg.solve(XtX, Xty)

    def pred_rd(p, sq):
        mux, muy, w = p
        xc = (X_va - 0.5) * 2.0
        xb = (np.hstack([xc, xc * xc]) if sq else xc).astype(np.float64) - mux
        return (xb @ w + muy).astype(np.float32)

    pnz = np.clip(pred_rd(fit_rd(nz_all, ix_tr, 160_000.0, True), True), 0.0, 1.0)
    edr = pred_rd(fit_rd(y, ix_nz_full, 30_000.0, False), False)
    np.savez_compressed(npz_path("ridge", fold), pnz_full=pnz, edr_full=edr)
    print(f"[ridge {fold}] ALL DONE in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------- Parent
def run_role(role, fold):
    r = subprocess.run([PY, os.path.abspath(__file__), "--role", role, "--fold", fold])
    if r.returncode != 0:
        raise RuntimeError(f"role={role} fold={fold} failed rc={r.returncode}")


def main_parent():
    t0 = time.time()
    ys, ms = [], []
    pillar_ics = {k: [] for k in ["tabm", "lgbm", "ridge", "v01_full_lgbm"]}
    blend_preds = []
    for fold in ["A", "B"]:
        for role in ["lgbm", "torch", "ridge"]:
            if not os.path.isfile(npz_path(role, fold)):
                run_role(role, fold)
        # parent needs only val targets/moons: light parquet read
        import pandas as pd
        va_start, va_end = FOLDS[fold][1], FOLDS[fold][2]
        yv = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"),
                             filters=[("moon", ">=", va_start), ("moon", "<=", va_end)])
        xv = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"),
                             filters=[("moon", ">=", va_start), ("moon", "<=", va_end)],
                             columns=["moon"])
        y_va = yv["target"].to_numpy(np.float32)
        m_va = xv["moon"].to_numpy(np.int32)
        ys.append(y_va)
        ms.append(m_va)

        lg = np.load(npz_path("lgbm", fold))
        tc = np.load(npz_path("torch", fold))
        rd = np.load(npz_path("ridge", fold))
        pnz_tm = 0.55 * tc["pnz_full"] + 0.45 * tc["pnz_rec"]
        edr_tm = 0.55 * tc["edr_full"] + 0.45 * tc["edr_rec"]
        pnz_lg = 0.55 * lg["pnz_full"] + 0.45 * lg["pnz_rec"]
        edr_lg = 0.55 * lg["edr_full"] + 0.45 * lg["edr_rec"]
        pnz_rd, edr_rd = rd["pnz_full"], rd["edr_full"]

        P = {
            "tabm": pw(pnz_tm * edr_tm),
            "lgbm": pw(pnz_lg * edr_lg),
            "ridge": pw(pnz_rd * edr_rd),
            "v01_full_lgbm": pw(lg["pnz_full"] * lg["edr_full"]),
        }
        for k, arr in P.items():
            pillar_ics[k].append(moon_ics(y_va, arr, m_va))
        blend_preds.append((pnz_tm, edr_tm, pnz_lg, edr_lg, pnz_rd, edr_rd))
        del lg, tc, rd
        gc.collect()

    y_va = np.concatenate(ys)
    m_va = np.concatenate(ms)
    res = {"protocol": "purged folds A(<=667|673-722) B(<=717|723-772), 5m embargo, moons>=250",
           "power": POWER, "n_oos_moons": int(len(np.unique(m_va)))}
    print("\n=== PILLARS (100 OOS moons) ===")
    for k, v in pillar_ics.items():
        ic = np.concatenate(v)
        res[k] = {"mean_ic": float(ic.mean()), "std": float(ic.std()),
                  "sharpe": float(ic.mean() / max(ic.std(), 1e-9) * np.sqrt(52))}
        print(f"  {k:16s} | Mean IC={ic.mean():.5f} | Std={ic.std():.4f} | Sharpe={res[k]['sharpe']:.2f}")

    # Simplex weight grid, step 0.05
    print("\n=== FUSION WEIGHT GRID (top 15 by Mean IC) ===")
    import itertools
    rows = []
    vals = [i / 20 for i in range(21)]
    for wa, wb in itertools.product(vals, vals):
        wc = round(1.0 - wa - wb, 3)
        if wc < -1e-9 or wc > 1.0:
            continue
        w = (wa, wb, max(wc, 0.0))
        per_fold_pred = []
        for (pnz_tm, edr_tm, pnz_lg, edr_lg, pnz_rd, edr_rd) in blend_preds:
            pnz_e = w[0] * pnz_tm + w[1] * pnz_lg + w[2] * pnz_rd
            edr_e = w[0] * edr_tm + w[1] * edr_lg + w[2] * edr_rd
            per_fold_pred.append(pw(pnz_e * edr_e))
        rows.append((w, per_fold_pred))
    best = []
    for w, per_fold_pred in rows:
        ic_cat = []
        for pred, (y_seg, m_seg) in zip(per_fold_pred, zip(ys, ms)):
            ic_cat.append(moon_ics(y_seg, pred, m_seg))
        ic = np.concatenate(ic_cat)
        best.append((float(ic.mean()), float(ic.std()), w))
    best.sort(reverse=True)
    for mic, sic, w in best[:15]:
        print(f"  W(T,L,R)={w} | Mean IC={mic:.5f} | Sharpe={mic/max(sic,1e-9)*np.sqrt(52):.2f}")

    res["grid_top15"] = [{"w": list(w), "mean_ic": mic} for mic, _, w in best[:15]]
    prod = next((mic for mic, _, w in best if abs(w[0]-W_PROD[0]) < 1e-9 and abs(w[1]-W_PROD[1]) < 1e-9), None)
    cand = next((mic for mic, _, w in best if abs(w[0]-W_CAND[0]) < 1e-9 and abs(w[1]-W_CAND[1]) < 1e-9), None)
    res["w_prod_mean_ic"] = prod
    res["w_cand_mean_ic"] = cand
    print(f"\n  production {W_PROD}: Mean IC={prod}")
    print(f"  candidate  {W_CAND}: Mean IC={cand}")
    print(f"  TOTAL {time.time()-t0:.0f}s")

    with open(os.path.join(OUT_DIR, "exp_v22_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {os.path.join(OUT_DIR, 'exp_v22_results.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["lgbm", "torch", "ridge"], default=None)
    ap.add_argument("--fold", choices=["A", "B"], default="A")
    a = ap.parse_args()
    if a.role is None:
        main_parent()
    elif a.role == "lgbm":
        role_lgbm(a.fold)
    elif a.role == "torch":
        role_torch(a.fold)
    else:
        role_ridge(a.fold)
