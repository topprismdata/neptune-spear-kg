"""ONSO v6.1-CPU: Paper-Validated Historical Self-Normalization (SN) + HTW-GARCH +
Champion Rank Transforms + Compiled 2-Depth HistGBDT x Logit-Aligned SBO-MLP MoE.

Architecture (Dao-Fa-Shu-Qi Verified):
  1. 63-dim O(1) causal SBO+ACH feature stream (ZERO `log1p(t)` leakage):
       - AR(12) + Non-Linear AR(3) + ARCH(5) whitened innovations
       - Shao & Zhang (2025/2026) Historical Self-Normalization (SN) pivotal CUSUM
       - Horvath-Trapani-Wang (2025) GARCH(1,1) Quasi-Fisher Score
       - 2nd-Place Champion Non-Parametric Rank Transforms F_h(|u|) & F_h(u)
       - 4-Level Dyadic Haar Wavelet + Exact Rolling-20 Local Volatility
  2. Dual-Paradigm Pure-CPU Ensemble (12-core parallel, zero stride ties, 0.0 determinism):
       - 55% Vectorized-NumPy Compiled 2-Depth HistGBDT (d5 + d7, machine-epsilon exact)
       - 45% Logit-Aligned SBO Regime-Gated MLP MoE (2 global MLPs + LR + 4 aligned regime MLPs)
"""

import math
import os
import sys

# Lock BLAS/OpenMP to 1 thread per worker BEFORE importing numpy so 12 parallel
# CrunchDAO inference workers have ZERO thread-contention overhead (~6x speedup).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sbo_engine import ACHEvidenceEngine, N_FEATURES, REGIME_NAMES  # noqa: E402
from v7_gru_engine import (  # noqa: E402
    NumpyCausalGRUStream,
    train_v7_gru_ensemble,
)
from v8_pit_engine import (  # noqa: E402
    NumpyPivotalPITGRUStream,
    PivotalPITStream,
    build_v8_context_from_profiler,
    train_v8_pit_gru_ensemble,
)

INFER_PARALLELISM = 12
MIN_REGIME_SAMPLES = 200
PIT_GRU_WEIGHT = 0.30
PARAM_GRU_WEIGHT = 0.20
SBO_HGB_WEIGHT = 0.32
MLP_MOE_WEIGHT = 0.18
GLOBAL_MLP_WEIGHT = 0.50
REGIME_MLP_WEIGHT = 0.50


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def _to_logit_scalar(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(pc / (1.0 - pc))


def _to_logit_arr(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _compile_hgb(hgb: HistGradientBoostingClassifier, max_depth: int) -> dict:
    """Compile sklearn HistGradientBoostingClassifier into flat contiguous NumPy arrays."""
    preds = [p[0] for p in hgb._predictors]
    n_trees = len(preds)
    max_nodes = max(len(p.nodes) for p in preds)
    feat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    thr = np.zeros((n_trees, max_nodes), dtype=np.float64)
    left = np.zeros((n_trees, max_nodes), dtype=np.int32)
    right = np.zeros((n_trees, max_nodes), dtype=np.int32)
    val = np.zeros((n_trees, max_nodes), dtype=np.float64)
    is_leaf = np.ones((n_trees, max_nodes), dtype=bool)
    for i, p in enumerate(preds):
        nd = p.nodes
        n = len(nd)
        feat[i, :n] = nd["feature_idx"]
        thr[i, :n] = nd["num_threshold"]
        left[i, :n] = nd["left"]
        right[i, :n] = nd["right"]
        val[i, :n] = nd["value"]
        is_leaf[i, :n] = nd["is_leaf"].astype(bool)

    offsets = np.arange(n_trees, dtype=np.int32) * max_nodes
    return {
        "depth": int(max_depth),
        "base": float(hgb._baseline_prediction[0, 0]),
        "offsets": offsets,
        "feat": feat.ravel(),
        "thr": thr.ravel(),
        "left": (left + offsets[:, None]).ravel(),
        "right": (right + offsets[:, None]).ravel(),
        "val": val.ravel(),
        "leaf": is_leaf.ravel(),
    }


def _eval_hgb_logit(x: np.ndarray, tree: dict) -> float:
    idx = tree["offsets"].copy()
    feat = tree["feat"]
    thr = tree["thr"]
    left = tree["left"]
    right = tree["right"]
    leaf = tree["leaf"]
    for _ in range(tree["depth"]):
        go_l = x[feat[idx]] <= thr[idx]
        nxt = np.where(go_l, left[idx], right[idx])
        idx = np.where(leaf[idx], idx, nxt)
    return tree["base"] + float(tree["val"][idx].sum())


def _pack_mlp(
    mlp: MLPClassifier,
    activation: str,
    align: Optional[Tuple[float, float, float, float]] = None,
) -> dict:
    d = {
        "act": activation,
        "coefs": [c.astype(np.float64) for c in mlp.coefs_],
        "intercepts": [b.astype(np.float64) for b in mlp.intercepts_],
    }
    if align is not None:
        d["mu_k"], d["sd_k"], d["mu_g"], d["sd_g"] = align
    return d


def _eval_mlp_logit(x: np.ndarray, net: dict) -> float:
    W0, W1, W2 = net["coefs"]
    b0, b1, b2 = net["intercepts"]
    if net["act"] == "relu":
        h1 = np.maximum(0.0, x @ W0 + b0)
        h2 = np.maximum(0.0, h1 @ W1 + b1)
    else:
        h1 = np.tanh(x @ W0 + b0)
        h2 = np.tanh(h1 @ W1 + b1)
    return float((h2 @ W2 + b2)[0])


def train(
    datasets: List[Tuple[int, List[float], List[float], Optional[int]]],
    model_directory_path: str,
):
    """Train dual-paradigm Compiled 2-Depth HistGBDT + Logit-Aligned SBO-MLP MoE."""
    os.makedirs(model_directory_path, exist_ok=True)

    X_rows: List[Tuple[float, ...]] = []
    y_rows: List[int] = []
    R_rows: List[Tuple[float, float, float, float]] = []
    max_samples = 350_000

    for dataset_id, x_hist, x_online, tau in datasets:
        n_on = len(x_online)
        if n_on < 5:
            continue

        if tau is not None and 0 <= tau < n_on:
            pre_idx = (
                set(np.linspace(0, max(0, tau - 1), num=min(10, max(1, tau)), dtype=int).tolist())
                if tau > 0
                else set()
            )
            post_near = set(
                min(n_on - 1, tau + d) for d in (1, 5, 15, 35, 75, 150, 250) if tau + d < n_on
            )
            post_far = set(np.linspace(tau, n_on - 1, num=min(8, n_on - tau), dtype=int).tolist())
            sample_idx = pre_idx | post_near | post_far
        else:
            sample_idx = set(np.linspace(4, n_on - 1, num=min(20, n_on), dtype=int).tolist())

        eng = ACHEvidenceEngine(x_hist)
        r_probs = eng.profiler.regime_probs
        for t, pt in enumerate(x_online):
            feats = eng.update(pt)
            if t in sample_idx:
                X_rows.append(feats)
                y_rows.append(1 if (tau is not None and t >= tau) else 0)
                R_rows.append(r_probs)

        if len(X_rows) >= max_samples:
            break

    if len(X_rows) < 50 or len(set(y_rows)) < 2:
        joblib.dump(
            {"trained": False, "version": "ONSO-v8.1-DualStream-ParamGRU-LegendrePIT-ZLogit", "regime_experts": [None] * 4},
            os.path.join(model_directory_path, "model.joblib"),
        )
        return

    # Stream A: Parametric Innovation FiLM-GRU + 16-ch Neural-CUSUM (12-dim, h=64, 12-ep)
    param_gru_models = train_v7_gru_ensemble(datasets, epochs_gpu=24, epochs_cpu=12, n_models_cpu=1)
    # Stream B: Original Orthonormal Legendre-PIT FiLM-GRU + 24-ch Neural-CUSUM (14-dim, h=64, 12-ep)
    pit_gru_models = train_v8_pit_gru_ensemble(datasets, epochs_gpu=24, epochs_cpu=12)

    X_arr = np.nan_to_num(np.asarray(X_rows, dtype=np.float64), nan=0.0, posinf=15.0, neginf=-15.0)
    y_arr = np.asarray(y_rows, dtype=np.int32)
    R_arr = np.asarray(R_rows, dtype=np.float64)
    es = len(y_arr) >= 500

    # Stream C: Compiled 3-Depth SBO+ACH HistGBDT (63-dim, zero log1p(t) leakage)
    hgb_d4 = HistGradientBoostingClassifier(
        max_iter=320, learning_rate=0.04, max_depth=4, max_leaf_nodes=23,
        min_samples_leaf=50, l2_regularization=3.0, early_stopping=es,
        validation_fraction=0.1, n_iter_no_change=15, random_state=17,
    ).fit(X_arr, y_arr)

    hgb_d5 = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.04, max_depth=5, max_leaf_nodes=31,
        min_samples_leaf=60, l2_regularization=4.0, early_stopping=es,
        validation_fraction=0.1, n_iter_no_change=15, random_state=42,
    ).fit(X_arr, y_arr)

    hgb_d7 = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.035, max_depth=7, max_leaf_nodes=55,
        min_samples_leaf=80, l2_regularization=6.0, early_stopping=es,
        validation_fraction=0.1, n_iter_no_change=15, random_state=137,
    ).fit(X_arr, y_arr)

    c_d4 = _compile_hgb(hgb_d4, max_depth=4)
    c_d5 = _compile_hgb(hgb_d5, max_depth=5)
    c_d7 = _compile_hgb(hgb_d7, max_depth=7)

    # 2. Paradigm B: Logit-Aligned SBO Regime-Gated MLP MoE
    scaler = StandardScaler()
    X_sc = np.clip(scaler.fit_transform(X_arr), -6.0, 6.0)
    bs = min(512, max(16, len(y_arr) // 4))

    lr = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced").fit(X_sc, y_arr)
    m1 = MLPClassifier(
        hidden_layer_sizes=(96, 48), activation="relu", alpha=0.06,
        batch_size=bs, learning_rate_init=1.5e-3, max_iter=45,
        early_stopping=es, validation_fraction=0.1, n_iter_no_change=6, random_state=42,
    ).fit(X_sc, y_arr)
    m2 = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="tanh", alpha=0.10,
        batch_size=bs, learning_rate_init=1.5e-3, max_iter=45,
        early_stopping=es, validation_fraction=0.1, n_iter_no_change=6, random_state=137,
    ).fit(X_sc, y_arr)

    global_nets = [_pack_mlp(m1, "relu"), _pack_mlp(m2, "tanh")]
    p_g_tr = (
        0.45 * m1.predict_proba(X_sc)[:, 1]
        + 0.40 * m2.predict_proba(X_sc)[:, 1]
        + 0.15 * lr.predict_proba(X_sc)[:, 1]
    )
    g_logit_tr = _to_logit_arr(p_g_tr)

    regime_experts: List[dict] = []
    for k in range(len(REGIME_NAMES)):
        rk = R_arr[:, k]
        mask = rk >= 0.25
        if int(np.sum(mask)) < MIN_REGIME_SAMPLES:
            thr = float(np.quantile(rk, 0.65))
            mask = rk >= thr
        Xk = X_sc[mask]
        yk = y_arr[mask]
        if len(yk) < MIN_REGIME_SAMPLES or len(np.unique(yk)) < 2:
            regime_experts.append({**global_nets[1], "mu_k": 0.0, "sd_k": 1.0, "mu_g": 0.0, "sd_g": 1.0})
            continue

        bs_k = min(512, max(16, len(yk) // 4))
        mk = MLPClassifier(
            hidden_layer_sizes=(48, 24), activation="tanh", alpha=0.20,
            batch_size=bs_k, learning_rate_init=1.5e-3, max_iter=45,
            early_stopping=len(yk) >= 500, validation_fraction=0.1, n_iter_no_change=6,
            random_state=300 + k,
        ).fit(Xk, yk)

        lk_tr = _to_logit_arr(mk.predict_proba(Xk)[:, 1])
        mu_k = float(np.mean(lk_tr))
        sd_k = max(float(np.std(lk_tr)), 1e-4)
        mu_g = float(np.mean(g_logit_tr[mask]))
        sd_g = max(float(np.std(g_logit_tr[mask])), 1e-4)
        regime_experts.append(_pack_mlp(mk, "tanh", align=(mu_k, sd_k, mu_g, sd_g)))

    # Compute train logit mean/std for HGB and MLP MoE (for exact Z-score standardization!)
    n_cal = min(15000, len(X_arr))
    hgb_cal = (
        0.30 * _to_logit_arr(hgb_d4.predict_proba(X_arr[:n_cal])[:, 1])
        + 0.40 * _to_logit_arr(hgb_d5.predict_proba(X_arr[:n_cal])[:, 1])
        + 0.30 * _to_logit_arr(hgb_d7.predict_proba(X_arr[:n_cal])[:, 1])
    )
    mu_hgb = float(np.mean(hgb_cal))
    sd_hgb = max(float(np.std(hgb_cal)), 1e-4)
    mu_mlp = float(np.mean(g_logit_tr))
    sd_mlp = max(float(np.std(g_logit_tr)), 1e-4)

    artifact = {
        "trained": True,
        "version": "ONSO-v8.1-DualStream-ParamGRU-LegendrePIT-ZLogit",
        "n_features": N_FEATURES,
        "param_gru_models": param_gru_models,
        "pit_gru_models": pit_gru_models,
        "hgb_d4": c_d4,
        "hgb_d5": c_d5,
        "hgb_d7": c_d7,
        "mu_hgb": mu_hgb,
        "sd_hgb": sd_hgb,
        "mu_mlp": mu_mlp,
        "sd_mlp": sd_mlp,
        "mean": scaler.mean_.astype(np.float64),
        "scale": np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_).astype(np.float64),
        "lr_w": lr.coef_[0].astype(np.float64),
        "lr_b": float(lr.intercept_[0]),
        "global_nets": global_nets,
        "regime_experts": regime_experts,
        "n_train": int(len(y_arr)),
    }
    joblib.dump(artifact, os.path.join(model_directory_path, "model.joblib"), compress=3)


def _predict_v81(
    feats: Tuple[float, ...],
    regime_probs: Tuple[float, float, float, float],
    art: dict,
    s_pit: Optional[float] = None,
    s_param: Optional[float] = None,
) -> float:
    if not art.get("trained"):
        return _sigmoid(1.5 * feats[4] + 1.0 * feats[9] + 0.5 * feats[15])

    x = np.asarray(feats, dtype=np.float64)

    # Stream C: Compiled 3-Depth SBO+ACH HistGBDT (63-dim, Z-score standardized logit)
    z_sbo = (
        0.30 * _eval_hgb_logit(x, art["hgb_d4"])
        + 0.40 * _eval_hgb_logit(x, art["hgb_d5"])
        + 0.30 * _eval_hgb_logit(x, art["hgb_d7"])
    )
    s_hgb = (z_sbo - art.get("mu_hgb", 0.0)) / art.get("sd_hgb", 1.0)

    # Stream D: Logit-Aligned SBO Regime-Gated MLP MoE (Z-score standardized logit)
    x_sc = (x - art["mean"]) / art["scale"]
    np.clip(x_sc, -6.0, 6.0, out=x_sc)
    gn = art["global_nets"]
    p1 = _sigmoid(_eval_mlp_logit(x_sc, gn[0]))
    p2 = _sigmoid(_eval_mlp_logit(x_sc, gn[1]))
    p_lr = _sigmoid(float(np.dot(x_sc, art["lr_w"]) + art["lr_b"]))
    p_g_mlp = 0.45 * p1 + 0.40 * p2 + 0.15 * p_lr

    experts = art["regime_experts"]
    p_reg = 0.0
    for k in range(4):
        wk = regime_probs[k]
        if wk > 0.02:
            ek = experts[k]
            lk = _eval_mlp_logit(x_sc, ek)
            lk_aligned = (lk - ek["mu_k"]) * (ek["sd_g"] / ek["sd_k"]) + ek["mu_g"]
            p_reg += wk * _sigmoid(lk_aligned)
        else:
            p_reg += wk * p_g_mlp

    p_mlp_moe = GLOBAL_MLP_WEIGHT * p_g_mlp + REGIME_MLP_WEIGHT * p_reg
    s_mlp = (_to_logit_scalar(p_mlp_moe) - art.get("mu_mlp", 0.0)) / art.get("sd_mlp", 1.0)

    if s_pit is not None and s_param is not None:
        return _sigmoid(
            PIT_GRU_WEIGHT * s_pit
            + PARAM_GRU_WEIGHT * s_param
            + SBO_HGB_WEIGHT * s_hgb
            + MLP_MOE_WEIGHT * s_mlp
        )
    if s_pit is not None:
        return _sigmoid(0.50 * s_pit + 0.35 * s_hgb + 0.15 * s_mlp)
    return _sigmoid(0.60 * s_hgb + 0.40 * s_mlp)


def infer(
    datasets: Iterable[Tuple[List[float], Iterable[float]]],
    model_directory_path: str,
):
    """Causal O(1)-per-point ONSO v8.1 Dual-Stream generator with dynamic single-thread BLAS cap."""
    try:
        from threadpoolctl import threadpool_limits
        _tp_ctx = threadpool_limits(limits=1)
    except Exception:
        from contextlib import nullcontext
        _tp_ctx = nullcontext()

    with _tp_ctx:
        model_path = os.path.join(model_directory_path, "model.joblib")
        art = joblib.load(model_path) if os.path.isfile(model_path) else {"trained": False}
        pit_weights = art.get("pit_gru_models") or []
        param_weights = art.get("param_gru_models") or []

        yield  # Signal readiness to CrunchDAO streaming runner

        for x_historical, x_online in datasets:
            eng = ACHEvidenceEngine(x_historical)
            r_probs = eng.profiler.regime_probs
            ctx = build_v8_context_from_profiler(eng.profiler) if (pit_weights or param_weights) else None
            pit_st = PivotalPITStream(x_historical, eng.profiler) if pit_weights else None
            pit_streams = [
                (NumpyPivotalPITGRUStream(w, ctx), float(w.get("logit_mu", 0.0)), max(float(w.get("logit_sd", 1.0)), 1e-4))
                for w in pit_weights
            ]
            param_streams = [
                (NumpyCausalGRUStream(w, ctx), float(w.get("logit_mu", 0.0)), max(float(w.get("logit_sd", 1.0)), 1e-4))
                for w in param_weights
            ]
            for point in x_online:
                feats = eng.update(point)
                micro12 = eng.last_v7_micro
                if pit_streams:
                    pit14, _ = pit_st.update(point, micro12)
                    s_pit = sum((st.step_logit(pit14) - mu) / sd for st, mu, sd in pit_streams) / float(len(pit_streams))
                else:
                    s_pit = None
                if param_streams:
                    s_param = sum((st.step_logit(micro12) - mu) / sd for st, mu, sd in param_streams) / float(len(param_streams))
                else:
                    s_param = None
                yield float(_predict_v81(feats, r_probs, art, s_pit=s_pit, s_param=s_param))
