#!/usr/bin/env python3
"""DSE v2.0 exp_v22b: HANDOFF iteration #1 second half — Feature-Family stats variant
of the v2.0 pillars on the SAME locked 100-moon Purged CV (folds A/B, 5m embargo).

Delta vs exp_v22 (Phase A):
  - build_feature_families on TRAIN rows only (corr>=0.72 greedy, >=3 members, last 40k rows)
  - append per-family (mean, std, tail_imbalance) to:
      * 2-Stage LGBM   : 1150 + 3F columns
      * TabM nz stage  : ushape(1150) (+ x^2 - 0.45) THEN fam stats appended raw
      * TabM dr stage  : linear(1150) + fam stats appended raw
  - Ridge stays RAW (HANDOFF scope: TabM + LGBM only). p_nz zero-gate preserved (2-stage).

Roles run in separate subprocesses (same macOS torch+lightgbm SIGSEGV isolation).

Usage:
  python3 exp_v22b_fam_100moon_cv.py                # parent
  python3 exp_v22b_fam_100moon_cv.py --role lgbm  --fold A
  python3 exp_v22b_fam_100moon_cv.py --role torch --fold A
"""
import os
import sys
import time
import gc
import json
import subprocess
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_v22_100moon_purged_cv as base  # noqa: E402  (reuses load_fold, folds, TabM, metrics)

ROOT = base.ROOT
OUT_DIR = base.OUT_DIR
PY = base.PY


def fam_npz(role, fold):
    return os.path.join(OUT_DIR, f"exp_v22b_{role}_fold{fold}.npz")


def build_feature_families(X_fit, corr_thr=0.72):
    sub = X_fit[-40000:] if len(X_fit) > 40000 else X_fit
    Xc = sub - sub.mean(axis=0)
    Xc = Xc / (np.linalg.norm(Xc, axis=0) + 1e-8)
    C = np.abs(Xc.T @ Xc)
    n_f = C.shape[0]
    visited = np.zeros(n_f, dtype=bool)
    families = []
    for i in range(n_f):
        if visited[i]:
            continue
        members = np.where((C[i] >= corr_thr) & (~visited))[0]
        visited[members] = True
        if len(members) >= 3:
            families.append(members)
    return families


def add_family_features(X, families):
    out = np.empty((X.shape[0], len(families) * 3), dtype=np.float32)
    for idx, mem in enumerate(families):
        blk = X[:, mem]
        out[:, idx * 3] = blk.mean(axis=1)
        out[:, idx * 3 + 1] = blk.std(axis=1)
        out[:, idx * 3 + 2] = (blk >= 0.99).mean(axis=1) - (blk <= 0.01).mean(axis=1)
    return out


def prepare(fold):
    """Load fold, fit families on TRAIN rows only, return augmented matrices + indices."""
    X, y, moons, ix_tr, ix_rec, ix_va = base.load_fold(fold)
    fams = build_feature_families(X[ix_tr])
    F = add_family_features(X, fams)
    X_aug = np.hstack([X, F]).astype(np.float32)
    del X
    gc.collect()
    print(f"[fam {fold}] families={len(fams)} -> {X_aug.shape[1]} cols", flush=True)
    return X_aug, y, moons, ix_tr, ix_rec, ix_va


def role_lgbm(fold):
    import lightgbm as lgb
    t0 = time.time()
    X, y, moons, ix_tr, ix_rec, ix_va = prepare(fold)
    nz_all = (y != 0.0).astype(np.int8)
    ix_nz_full = ix_tr[y[ix_tr] != 0]
    ix_nz_rec = ix_rec[y[ix_rec] != 0]
    X_va = X[ix_va]
    out = {}
    for tag, ix_fit, ix_nz, seed in [("full", ix_tr, ix_nz_full, 42), ("rec", ix_rec, ix_nz_rec, 137)]:
        c = lgb.LGBMClassifier(**base.LGB_PARAMS, random_state=seed, n_jobs=-1)
        c.fit(X[ix_fit], nz_all[ix_fit])
        out[f"pnz_{tag}"] = c.predict_proba(X_va)[:, 1].astype(np.float32)
        r = lgb.LGBMRegressor(**base.LGB_PARAMS, random_state=seed, n_jobs=-1)
        r.fit(X[ix_nz], y[ix_nz])
        out[f"edr_{tag}"] = r.predict(X_va).astype(np.float32)
        del c, r
        gc.collect()
        print(f"[fam-lgbm {fold} {tag}] done ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(fam_npz("lgbm", fold), **out)
    print(f"[fam-lgbm {fold}] ALL DONE ({time.time()-t0:.0f}s)", flush=True)


def role_torch(fold):
    import torch
    t0 = time.time()
    torch.manual_seed(0)
    dev = base._dev()
    print(f"[fam-torch {fold}] device={dev}", flush=True)
    X, y, moons, ix_tr, ix_rec, ix_va = prepare(fold)
    nz_all = (y != 0.0).astype(np.float32)
    ix_nz_full = ix_tr[y[ix_tr] != 0]
    ix_nz_rec = ix_rec[y[ix_rec] != 0]
    X_va = X[ix_va]

    out = {}
    for tag, ix_fit, ix_nz, ep_nz, ep_dr, seed_nz, seed_dr in [
        ("full", ix_tr, ix_nz_full, 4, 8, 42, 137),
        ("rec", ix_rec, ix_nz_rec, 5, 10, 2026, 314),
    ]:
        # U-Shape doubles ALL cols incl. family stats (fam squared too) —
        # documented variant "U-Shape + Family", faithful to HANDOFF scope.
        m1, xf1 = base.fit_tabm(X, nz_all, ix_fit, True, True, ep_nz, 192, 0.25, 0.45, 6e-4, 0.05, 2048, seed_nz, dev)
        out[f"pnz_{tag}"] = np.clip(base.pred_tabm(m1, xf1, X_va, dev, is_clf=True), 0.0, 1.0)
        del m1
        m2, xf2 = base.fit_tabm(X, y, ix_nz, False, False, ep_dr, 160, 0.30, 0.50, 6e-4, 0.08, 1024, seed_dr, dev)
        out[f"edr_{tag}"] = base.pred_tabm(m2, xf2, X_va, dev, is_clf=False)
        del m2
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"[fam-torch {fold} {tag}] done ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(fam_npz("torch", fold), **out)
    print(f"[fam-torch {fold}] ALL DONE ({time.time()-t0:.0f}s)", flush=True)


def main_parent():
    t0 = time.time()
    ys, ms = [], []
    pillar_ics = {k: [] for k in ["tabm_fam", "lgbm_fam"]}
    blends = []
    for fold in ["A", "B"]:
        for role in ["lgbm", "torch"]:
            if not os.path.isfile(fam_npz(role, fold)):
                r = subprocess.run([PY, os.path.abspath(__file__), "--role", role, "--fold", fold])
                if r.returncode != 0:
                    raise RuntimeError(f"role={role} fold={fold} failed rc={r.returncode}")
        import pandas as pd
        va_start, va_end = base.FOLDS[fold][1], base.FOLDS[fold][2]
        yv = pd.read_parquet(os.path.join(base.DATA_DIR, "y.reduced.parquet"),
                             filters=[("moon", ">=", va_start), ("moon", "<=", va_end)])
        xv = pd.read_parquet(os.path.join(base.DATA_DIR, "X.reduced.parquet"),
                             filters=[("moon", ">=", va_start), ("moon", "<=", va_end)],
                             columns=["moon"])
        y_va, m_va = yv["target"].to_numpy(np.float32), xv["moon"].to_numpy(np.int32)
        ys.append(y_va)
        ms.append(m_va)
        lg = np.load(fam_npz("lgbm", fold))
        tc = np.load(fam_npz("torch", fold))
        pnz_tm = 0.55 * tc["pnz_full"] + 0.45 * tc["pnz_rec"]
        edr_tm = 0.55 * tc["edr_full"] + 0.45 * tc["edr_rec"]
        pnz_lg = 0.55 * lg["pnz_full"] + 0.45 * lg["pnz_rec"]
        edr_lg = 0.55 * lg["edr_full"] + 0.45 * lg["edr_rec"]
        p_tm, p_lg = base.pw(pnz_tm * edr_tm), base.pw(pnz_lg * edr_lg)
        pillar_ics["tabm_fam"].append(base.moon_ics(y_va, p_tm, m_va))
        pillar_ics["lgbm_fam"].append(base.moon_ics(y_va, p_lg, m_va))
        blends.append((pnz_tm, edr_tm, pnz_lg, edr_lg))
        del lg, tc
        gc.collect()

    y_cat, m_cat = np.concatenate(ys), np.concatenate(ms)
    res = {"variant": "feature-family (corr>=0.72, mean/std/tail_imbalance) on TabM+LGBM",
           "protocol": base.FOLDS, "power": base.POWER}
    print("\n=== FAMILY PILLARS (100 OOS moons) ===")
    for k, v in pillar_ics.items():
        ic = np.concatenate(v)
        res[k] = {"mean_ic": float(ic.mean()), "std": float(ic.std())}
        print(f"  {k:12s} | Mean IC={ic.mean():.5f} | Std={ic.std():.4f} | Sharpe={ic.mean()/max(ic.std(),1e-9)*np.sqrt(52):.2f}")

    import itertools
    rows = []
    vals = [i / 20 for i in range(21)]
    for wa, wb in itertools.product(vals, vals):
        wc = round(1.0 - wa - wb, 3)
        if wc < -1e-9 or wc > 1.0:
            continue
        w = (wa, wb, max(wc, 0.0))  # ridge weight irrelevant here (no ridge preds in blends)
        per = []
        for (pnz_tm, edr_tm, pnz_lg, edr_lg) in blends:
            per.append(base.pw((w[0] * pnz_tm + w[1] * pnz_lg) * (w[0] * edr_tm + w[1] * edr_lg)))
        ic = np.concatenate([base.moon_ics(y_s, p, m_s) for p, (y_s, m_s) in zip(per, zip(ys, ms))])
        rows.append((float(ic.mean()), w))
    rows.sort(reverse=True)
    print("\n=== FAM FUSION GRID (TabM/LGBM only, top 10) ===")
    for mic, w in rows[:10]:
        print(f"  W(T,L)={w[:2]} | Mean IC={mic:.5f}")
    res["grid_top10"] = [{"w": list(w[:2]), "mean_ic": mic} for mic, w in rows[:10]]
    print(f"\nTOTAL {time.time()-t0:.0f}s")
    with open(os.path.join(OUT_DIR, "exp_v22b_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved -> {os.path.join(OUT_DIR, 'exp_v22b_results.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["lgbm", "torch"], default=None)
    ap.add_argument("--fold", choices=["A", "B"], default="A")
    a = ap.parse_args()
    if a.role is None:
        main_parent()
    elif a.role == "lgbm":
        role_lgbm(a.fold)
    else:
        role_torch(a.fold)
