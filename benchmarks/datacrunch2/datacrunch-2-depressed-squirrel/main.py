"""DataCrunch #2 — ONSO-DSE v2.0 (3-Pillar Clean 2-Stage Bayes Ensemble on gcp-gpu).

Validated on locked Purged Walk-Forward CV (50 OOS moons 723..772, identical 245m window):
  - U-Shape 2-Stage Ridge: P(nz) AUC=78.19% | Dir-IC=0.0585 | Full IC=0.03959
  - Clean 2-Stage TabM (ICLR 2025, K=16, Per-Head BCE+MSE, U-Shape): P(nz) AUC=78.63% | Dir-IC=0.0627 | Full IC=0.05501 (+38.9%!)
  (vs prior v0.1 full-history LGBM 0.04300 and 416m LGBM 0.05114!)

Architecture (Exact Cross-Stage Bayes Fusion — ZERO std_by_moon distortion, exact P(y!=0) zero-gate):
  - Pillar 1 (55%): Clean 2-Stage TabM-UShape (K=16 BatchEnsemble, CUDA gcp-gpu)
       * Model A: FULL-history window (maximum rare non-zero tail samples)
       * Model B: 416-moon rolling window (regime freshness)
       * Stage 1 P(y!=0): [2(x-0.5), 4(x-0.5)^2 - 0.45] -> Per-Head BCE (p_in=0.25, p_h=0.45, wd=0.05)
       * Stage 2 E[y|nz]: 2(x-0.5) -> Per-Head MSE on y!=0 ONLY (p_in=0.30, p_h=0.50, wd=0.08)
  - Pillar 2 (30%): 2-Stage LightGBM (max_bin=31, FULL + 416-moon bag)
  - Pillar 3 (15%): U-Shape 2-Stage Cholesky Ridge (CUDA-accelerated closed-form anchor)
  - Final: clip(sign(mu_dir_ens) * |p_nz_ens * mu_dir_ens| ** 1.50, -10, 10)
"""

import os
import sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_IS_CUDA = torch.cuda.is_available()
_IS_LINUX = sys.platform.startswith("linux")
_N_CPU = os.cpu_count() or 4

WINDOW_RECENT = 416
POWER = 1.50
# v2.1: grid-best from exp_v22 100m Purged CV (0.06160; band flat [0.0613,0.0616], results/exp_v22_results.json)
W_TABM = 0.50
W_LGBM = 0.25
W_RIDGE = 0.25

LGB_PARAMS = dict(
    n_estimators=320,
    learning_rate=0.05,
    num_leaves=63,
    max_bin=31,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=10.0,
    n_jobs=-1 if (_IS_CUDA or _IS_LINUX) else 1,
    verbose=-1,
)


def _model_path(model_directory_path: str) -> str:
    return os.path.join(model_directory_path, "model.joblib")


def _feature_columns(X: pd.DataFrame):
    return [c for c in X.columns if c.startswith("Feature_")]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if sys.platform.startswith("linux"):
        torch.set_num_threads(min(12, os.cpu_count() or 4))
    else:
        # Avoid macOS dual-libomp clash between PyTorch and LightGBM
        torch.set_num_threads(1)
    return torch.device("cpu")


class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, k: int = 16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(k, out_f))
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.normal_(self.r, 1.0, 0.15)
        nn.init.normal_(self.s, 1.0, 0.15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class CleanTabM(nn.Module):
    """Memory-lean ICLR 2025 TabM (K=16 BatchEnsemble MLP) for collinear 7-bin features."""

    def __init__(self, in_d: int, hidden: int = 192, k: int = 16, p_in: float = 0.25, p_h: float = 0.45):
        super().__init__()
        self.k = k
        self.in_drop = nn.Dropout(p_in)
        self.l1 = nn.Linear(in_d, hidden)
        self.s1 = nn.Parameter(torch.ones(k, hidden))
        self.b1 = nn.Parameter(torch.zeros(k, hidden))
        nn.init.normal_(self.s1, 1.0, 0.15)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop1 = nn.Dropout(p_h)
        self.l2 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.ln2 = nn.LayerNorm(hidden // 2)
        self.drop2 = nn.Dropout(p_h)
        self.head = BatchEnsembleLinear(hidden // 2, 1, k=k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.l1(self.in_drop(x)).unsqueeze(1) * self.s1.unsqueeze(0) + self.b1.unsqueeze(0)
        h = self.drop1(F.silu(self.ln1(h)))
        h = self.drop2(F.silu(self.ln2(self.l2(h))))
        return self.head(h).squeeze(-1)  # (B, K)


def _xform_ushape(t: torch.Tensor) -> torch.Tensor:
    xc = (t - 0.5) * 2.0
    return torch.cat([xc, xc * xc - 0.45], dim=-1)


def _xform_lin(t: torch.Tensor) -> torch.Tensor:
    return (t - 0.5) * 2.0


def _fit_ridge_gpu(X_np: np.ndarray, y_np: np.ndarray, idx: np.ndarray, alpha: float, ushape: bool, device: torch.device) -> dict:
    """Zero-copy exact normal-equation Ridge on CUDA/CPU."""
    d_raw = X_np.shape[1]
    d = d_raw * 2 if ushape else d_raw
    xf = _xform_ushape if ushape else _xform_lin
    XtX = torch.zeros((d, d), dtype=torch.float32, device=device)
    Xty = torch.zeros(d, dtype=torch.float32, device=device)
    sx = torch.zeros(d, dtype=torch.float32, device=device)
    sy = 0.0
    n_tot = len(idx)
    bs = 65536
    for s in range(0, n_tot, bs):
        b = idx[s : s + bs]
        xb = xf(torch.from_numpy(X_np[b]).to(device))
        yb = torch.from_numpy(y_np[b]).to(device)
        sx += xb.sum(dim=0)
        sy += float(yb.sum().item())
    mu_x = sx / float(n_tot)
    mu_y = sy / float(n_tot)
    for s in range(0, n_tot, bs):
        b = idx[s : s + bs]
        xb = xf(torch.from_numpy(X_np[b]).to(device)) - mu_x
        yb = torch.from_numpy(y_np[b]).to(device) - mu_y
        XtX += xb.T @ xb
        Xty += xb.T @ yb
    XtX.diagonal().add_(alpha)
    w = torch.linalg.solve(XtX.cpu().double(), Xty.cpu().double()).float()
    return {
        "mu_x": mu_x.cpu().numpy().astype(np.float32),
        "mu_y": float(mu_y),
        "w": w.numpy().astype(np.float32),
        "ushape": bool(ushape),
    }


def _pred_ridge(X_np: np.ndarray, rd: dict, device: torch.device) -> np.ndarray:
    xf = _xform_ushape if rd["ushape"] else _xform_lin
    mu_x = torch.from_numpy(rd["mu_x"]).to(device)
    w = torch.from_numpy(rd["w"]).to(device)
    out = np.empty(len(X_np), dtype=np.float32)
    bs = 65536
    with torch.no_grad():
        for s in range(0, len(X_np), bs):
            xb = xf(torch.from_numpy(X_np[s : s + bs]).to(device)) - mu_x
            out[s : s + bs] = (xb @ w + rd["mu_y"]).cpu().numpy()
    return out


def _fit_tabm_stage(
    X_np: np.ndarray,
    target_np: np.ndarray,
    idx: np.ndarray,
    is_clf: bool,
    ushape: bool,
    epochs: int,
    hidden: int,
    k: int,
    p_in: float,
    p_h: float,
    lr: float,
    wd: float,
    bs: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    d_raw = X_np.shape[1]
    in_d = d_raw * 2 if ushape else d_raw
    xf = _xform_ushape if ushape else _xform_lin

    model = CleanTabM(in_d=in_d, hidden=hidden, k=k, p_in=p_in, p_h=p_h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for s in range(0, len(perm), bs):
            b = perm[s : s + bs]
            xb = xf(torch.from_numpy(X_np[b]).to(device))
            yb = torch.from_numpy(target_np[b]).to(device).unsqueeze(1).expand(-1, k)
            out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out, yb) if is_clf else F.mse_loss(out, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    return {
        "in_d": in_d,
        "hidden": hidden,
        "k": k,
        "p_in": p_in,
        "p_h": p_h,
        "is_clf": is_clf,
        "ushape": ushape,
        "state": {name: val.detach().cpu().half() for name, val in model.state_dict().items()},
    }


def _pred_tabm(X_np: np.ndarray, ckpt: dict, device: torch.device) -> np.ndarray:
    model = CleanTabM(
        in_d=ckpt["in_d"],
        hidden=ckpt["hidden"],
        k=ckpt["k"],
        p_in=ckpt["p_in"],
        p_h=ckpt["p_h"],
    ).to(device)
    state = {name: val.to(device=device, dtype=torch.float32) for name, val in ckpt["state"].items()}
    model.load_state_dict(state)
    model.eval()
    xf = _xform_ushape if ckpt["ushape"] else _xform_lin
    is_clf = ckpt["is_clf"]
    out = np.empty(len(X_np), dtype=np.float32)
    bs = 16384
    with torch.no_grad():
        for s in range(0, len(X_np), bs):
            xb = xf(torch.from_numpy(X_np[s : s + bs]).to(device))
            logits = model(xb)
            if is_clf:
                out[s : s + bs] = torch.sigmoid(logits).mean(dim=1).cpu().numpy()
            else:
                out[s : s + bs] = logits.mean(dim=1).cpu().numpy()
    return out


def train(X_train, y_train, model_directory_path, loop_moon=None, embargo=None):
    os.makedirs(model_directory_path, exist_ok=True)
    device = _get_device()
    is_cuda = device.type == "cuda"
    features = _feature_columns(X_train)

    moons = X_train["moon"].to_numpy(np.int32)
    max_moon = int(np.max(moons))
    X_all = X_train[features].to_numpy(np.float32)
    np.nan_to_num(X_all, copy=False, nan=0.5)
    y_all = y_train["target"].to_numpy(np.float32)
    np.nan_to_num(y_all, copy=False, nan=0.0)
    nz_all = (y_all != 0.0).astype(np.float32)

    ix_full = np.arange(len(y_all), dtype=np.int64)
    ix_rec = np.flatnonzero(moons > (max_moon - WINDOW_RECENT))
    if len(ix_rec) < 20_000:
        ix_rec = ix_full
    ix_nz_full = ix_full[y_all != 0.0]
    ix_nz_rec = ix_rec[y_all[ix_rec] != 0.0]

    # Epoch budget scaled cleanly for CUDA gcp-gpu vs 16-vCPU Linux aws-cpu vs macOS smoke
    if is_cuda:
        ep_nz_full, ep_dr_full, ep_nz_rec, ep_dr_rec = 8, 14, 10, 16
        hidden_nz, hidden_dr = 256, 192
    elif _IS_LINUX:
        ep_nz_full, ep_dr_full, ep_nz_rec, ep_dr_rec = 4, 8, 5, 10
        hidden_nz, hidden_dr = 192, 160
    else:
        ep_nz_full, ep_dr_full, ep_nz_rec, ep_dr_rec = 1, 2, 1, 2
        hidden_nz, hidden_dr = 128, 128

    # Pillar 2 FIRST (before PyTorch OpenMP pool init to prevent dual-libomp clash!):
    # 2-Stage LightGBM (max_bin=31, Full-History + 416-Moon Bag!)
    lgb_nz_full = lgb.LGBMClassifier(**LGB_PARAMS, random_state=42).fit(X_all, nz_all.astype(np.int8))
    lgb_dr_full = lgb.LGBMRegressor(**LGB_PARAMS, random_state=42).fit(X_all[ix_nz_full], y_all[ix_nz_full])
    lgb_nz_rec = lgb.LGBMClassifier(**LGB_PARAMS, random_state=137).fit(X_all[ix_rec], nz_all[ix_rec].astype(np.int8))
    lgb_dr_rec = lgb.LGBMRegressor(**LGB_PARAMS, random_state=137).fit(X_all[ix_nz_rec], y_all[ix_nz_rec])

    # Pillar 1: Clean 2-Stage TabM-UShape (Full-History + 416-Moon Freshness Bag!)
    tm_nz_full = _fit_tabm_stage(
        X_all, nz_all, ix_full, is_clf=True, ushape=True, epochs=ep_nz_full,
        hidden=hidden_nz, k=16, p_in=0.25, p_h=0.45, lr=6e-4, wd=0.05, bs=2048, seed=42, device=device,
    )
    tm_dr_full = _fit_tabm_stage(
        X_all, y_all, ix_nz_full, is_clf=False, ushape=False, epochs=ep_dr_full,
        hidden=hidden_dr, k=16, p_in=0.30, p_h=0.50, lr=6e-4, wd=0.08, bs=1024, seed=137, device=device,
    )
    tm_nz_rec = _fit_tabm_stage(
        X_all, nz_all, ix_rec, is_clf=True, ushape=True, epochs=ep_nz_rec,
        hidden=hidden_nz, k=16, p_in=0.25, p_h=0.45, lr=6e-4, wd=0.05, bs=2048, seed=2026, device=device,
    )
    tm_dr_rec = _fit_tabm_stage(
        X_all, y_all, ix_nz_rec, is_clf=False, ushape=False, epochs=ep_dr_rec,
        hidden=hidden_dr, k=16, p_in=0.30, p_h=0.50, lr=6e-4, wd=0.08, bs=1024, seed=314, device=device,
    )

    # Pillar 3: U-Shape 2-Stage Cholesky Ridge (Exact Closed-Form Anchor, CUDA-fast!)
    rd_nz = _fit_ridge_gpu(X_all, nz_all, ix_full, alpha=160_000.0, ushape=True, device=device)
    rd_dr = _fit_ridge_gpu(X_all, y_all, ix_nz_full, alpha=30_000.0, ushape=False, device=device)

    bundle = {
        "version": "ONSO-DSE-v2.0-TabM2St-LGBM2St-UShapeRidge-ExactBayes",
        "features": features,
        "tm_nz_full": tm_nz_full,
        "tm_dr_full": tm_dr_full,
        "tm_nz_rec": tm_nz_rec,
        "tm_dr_rec": tm_dr_rec,
        "lgb_nz_full": lgb_nz_full,
        "lgb_dr_full": lgb_dr_full,
        "lgb_nz_rec": lgb_nz_rec,
        "lgb_dr_rec": lgb_dr_rec,
        "rd_nz": rd_nz,
        "rd_dr": rd_dr,
    }
    joblib.dump(bundle, _model_path(model_directory_path), compress=3)


def infer(X_test, model_directory_path, loop_moon=None, embargo=None):
    prediction = X_test[["id", "moon"]].copy()
    device = _get_device()
    bundle = joblib.load(_model_path(model_directory_path))
    X_all = X_test[bundle["features"]].to_numpy(np.float32)
    np.nan_to_num(X_all, copy=False, nan=0.5)

    # Pillar 1: Clean 2-Stage TabM (55% Full + 45% Recent 416m)
    pnz_tm = 0.55 * _pred_tabm(X_all, bundle["tm_nz_full"], device) + 0.45 * _pred_tabm(X_all, bundle["tm_nz_rec"], device)
    edr_tm = 0.55 * _pred_tabm(X_all, bundle["tm_dr_full"], device) + 0.45 * _pred_tabm(X_all, bundle["tm_dr_rec"], device)

    # Pillar 2: 2-Stage LightGBM (55% Full + 45% Recent 416m)
    pnz_lg = 0.55 * bundle["lgb_nz_full"].predict_proba(X_all)[:, 1] + 0.45 * bundle["lgb_nz_rec"].predict_proba(X_all)[:, 1]
    edr_lg = 0.55 * bundle["lgb_dr_full"].predict(X_all) + 0.45 * bundle["lgb_dr_rec"].predict(X_all)

    # Pillar 3: U-Shape 2-Stage Cholesky Ridge
    pnz_rd = np.clip(_pred_ridge(X_all, bundle["rd_nz"], device), 0.0, 1.0)
    edr_rd = _pred_ridge(X_all, bundle["rd_dr"], device)

    # Exact Cross-Stage Bayes Fusion (ZERO std_by_moon distortion, exact P(y!=0) zero-gate!)
    pnz_ens = W_TABM * pnz_tm + W_LGBM * pnz_lg + W_RIDGE * pnz_rd
    edr_ens = W_TABM * edr_tm + W_LGBM * edr_lg + W_RIDGE * edr_rd
    raw = pnz_ens * edr_ens
    pred = np.sign(raw) * (np.abs(raw) ** POWER)
    prediction["prediction"] = np.clip(pred, -10.0, 10.0).astype("float64")
    return prediction
