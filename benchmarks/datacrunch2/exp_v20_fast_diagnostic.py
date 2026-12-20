#!/usr/bin/env python3
"""Ultra-light (<25s, low RAM) 100-Moon DataCrunch #2 Diagnostic using PyTorch MPS/BLAS."""
import os, time
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np, pandas as pd, torch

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

def ridge_mps(X_np, y_np, tr_idx, va_idx, alpha=50000.0, w_tr=None, dev="mps"):
    """GPU-accelerated normal-equation Ridge with zero full-matrix copies!"""
    d = X_np.shape[1]
    XtX = torch.zeros((d, d), dtype=torch.float32, device=dev)
    Xty = torch.zeros(d, dtype=torch.float32, device=dev)
    # Pass 1: mean
    sx = torch.zeros(d, dtype=torch.float64, device="cpu")
    sy = 0.0
    wsum = 0.0
    bs = 65536
    for s in range(0, len(tr_idx), bs):
        ix = tr_idx[s:s+bs]
        xb = X_np[ix]
        yb = y_np[ix]
        if w_tr is None:
            sx += xb.sum(axis=0, dtype=np.float64)
            sy += float(yb.sum(dtype=np.float64))
            wsum += len(ix)
        else:
            wb = w_tr[s:s+bs]
            sx += (xb.T @ wb)
            sy += float(np.dot(yb, wb))
            wsum += float(wb.sum())
    mu_x_np = (sx / wsum).numpy().astype(np.float32)
    mu_y = float(sy / wsum)
    mu_x = torch.from_numpy(mu_x_np).to(dev)
    for s in range(0, len(tr_idx), bs):
        ix = tr_idx[s:s+bs]
        xb = torch.from_numpy(X_np[ix]).to(dev) - mu_x
        yb = torch.from_numpy(y_np[ix] - mu_y).to(dev)
        if w_tr is None:
            XtX += xb.T @ xb
            Xty += xb.T @ yb
        else:
            wb = torch.from_numpy(w_tr[s:s+bs].astype(np.float32)).to(dev)
            XtX += (xb * wb.unsqueeze(1)).T @ xb
            Xty += (xb * wb.unsqueeze(1)).T @ yb
    XtX.diagonal().add_(alpha)
    w = torch.linalg.solve(XtX.cpu().double(), Xty.cpu().double()).float().to(dev)
    Xva = torch.from_numpy(X_np[va_idx]).to(dev) - mu_x
    return (Xva @ w + mu_y).cpu().numpy()

def power_t(x, p):
    return np.sign(x) * (np.abs(x) ** p)

def main():
    t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device={dev}")
    # Load ONLY moons >= 300 to stay super light in RAM? No, need full for raw_full test; parquet is 7.5GB float32.
    # Read columns incrementally or direct numpy:
    X_df = pd.read_parquet(os.path.join(DATA_DIR, "X.reduced.parquet"))
    y_df = pd.read_parquet(os.path.join(DATA_DIR, "y.reduced.parquet"))
    fcols = [c for c in X_df.columns if c.startswith("Feature_")]
    moons = X_df["moon"].to_numpy(dtype=np.int32)
    y_all = y_df["target"].to_numpy(dtype=np.float32)
    X_all = X_df[fcols].to_numpy(dtype=np.float32, copy=False)
    del X_df, y_df
    print(f"Loaded {X_all.shape} in {time.time()-t0:.1f}s")

    folds = [(667, 673, 722), (717, 723, 772)]
    res = {k: [] for k in ["rd_full", "rd_416", "rd_260", "rd_recw", "rd_2st_416", "rd_3cls_416"]}
    ys, ms = [], []

    for fi, (tr_end, vs, ve) in enumerate(folds, 1):
        ft = time.time()
        ix_full = np.flatnonzero(moons <= tr_end)
        ix_416 = np.flatnonzero((moons > tr_end - 416) & (moons <= tr_end))
        ix_260 = np.flatnonzero((moons > tr_end - 260) & (moons <= tr_end))
        ix_va = np.flatnonzero((moons >= vs) & (moons <= ve))
        ix_nz = ix_416[y_all[ix_416] != 0]
        ys.append(y_all[ix_va]); ms.append(moons[ix_va])

        res["rd_full"].append(ridge_mps(X_all, y_all, ix_full, ix_va, alpha=80000.0, dev=dev))
        res["rd_416"].append(ridge_mps(X_all, y_all, ix_416, ix_va, alpha=50000.0, dev=dev))
        res["rd_260"].append(ridge_mps(X_all, y_all, ix_260, ix_va, alpha=40000.0, dev=dev))
        w_rec = np.exp(-((tr_end - moons[ix_full]).astype(np.float64)) / 300.0)
        res["rd_recw"].append(ridge_mps(X_all, y_all, ix_full, ix_va, alpha=50000.0, w_tr=w_rec, dev=dev))

        nz_f = (y_all != 0).astype(np.float32)
        pnz = np.clip(ridge_mps(X_all, nz_f, ix_416, ix_va, alpha=50000.0, dev=dev), 0.0, 1.0)
        edir = ridge_mps(X_all, y_all, ix_nz, ix_va, alpha=10000.0, dev=dev)
        res["rd_2st_416"].append(pnz * edir)

        ppos = np.clip(ridge_mps(X_all, (y_all > 0).astype(np.float32), ix_416, ix_va, alpha=50000.0, dev=dev), 0.0, 1.0)
        pneg = np.clip(ridge_mps(X_all, (y_all < 0).astype(np.float32), ix_416, ix_va, alpha=50000.0, dev=dev), 0.0, 1.0)
        res["rd_3cls_416"].append(ppos - pneg)
        print(f"Fold {fi} done in {time.time()-ft:.1f}s")

    y_cat = np.concatenate(ys); m_cat = np.concatenate(ms)
    print("\n=== 1. WINDOW & FORMULATION COMPARISON (100 OOS MOONS 673..772) ===")
    for k, pl in res.items():
        pc = np.concatenate(pl)
        print(f"  {k:14s} | p=1.00: {moon_ics(y_cat,pc,m_cat).mean():.5f} | p=1.50: {moon_ics(y_cat,power_t(pc,1.5),m_cat).mean():.5f} | p=1.75: {moon_ics(y_cat,power_t(pc,1.75),m_cat).mean():.5f}")

    p2s = np.concatenate(res["rd_2st_416"])
    p3c = np.concatenate(res["rd_3cls_416"])
    print("\n=== 2. POWER SWEEP (rd_2st_416) ===")
    for pw in [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]:
        ics = moon_ics(y_cat, power_t(p2s, pw), m_cat)
        print(f"  p={pw:.2f} | Mean IC={ics.mean():.5f} | Std={ics.std():.4f} | Sharpe={ics.mean()/ics.std()*np.sqrt(52):.2f}")

    def zmoon(a):
        out = np.empty_like(a)
        for m in np.unique(m_cat):
            mk = m_cat == m
            out[mk] = (a[mk] - a[mk].mean()) / (a[mk].std() + 1e-8)
        return out
    print("\n=== 3. std_by_moon EFFECT (EXACT TEST OF v1.1 REGRESSION!) ===")
    print(f"  RAW p2s (no z) p=1.75      : {moon_ics(y_cat, power_t(p2s, 1.75), m_cat).mean():.5f}")
    print(f"  Z-MOON p2s p=1.75          : {moon_ics(y_cat, power_t(zmoon(p2s), 1.75), m_cat).mean():.5f}")
    print(f"  RAW p3c (no z) p=1.75      : {moon_ics(y_cat, power_t(p3c, 1.75), m_cat).mean():.5f}")
    print(f"  Z-MOON p3c p=1.75          : {moon_ics(y_cat, power_t(zmoon(p3c), 1.75), m_cat).mean():.5f}")
    print(f"  RAW 0.5*p2s+0.5*p3c p=1.75 : {moon_ics(y_cat, power_t(0.5*p2s+0.5*p3c, 1.75), m_cat).mean():.5f}")

    ics100 = moon_ics(y_cat, power_t(p2s, 1.75), m_cat)
    w9 = [round(float(ics100[i:i+9].mean()), 4) for i in range(0, len(ics100)-8, 9)]
    print(f"\n=== 4. 9-MOON CHUNK NOISE (True 100m Mean={ics100.mean():.5f}) ===")
    print("  chunks:", w9, f"| min={min(w9):.4f} max={max(w9):.4f}")
    print(f"Total time: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
