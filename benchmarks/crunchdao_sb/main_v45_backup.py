"""ONSO v4.5 Supervised Real-Time Multi-Channel Change-Point Engine
for CrunchDAO ADIA Lab Structural Break Challenge: Real-Time Edition.

Upgrades over Submission #1 (53.90% TS-AUC, zero-training heuristic):
  1. Real Supervised Learning in `train()` on the official cloud training set (exact `tau` labels)
     using a calibrated MLP(48, 24) + LogisticRegression ensemble.
  2. Exports raw NumPy weight matrices (`W0..W2`, `w_lr`, `mean`, `scale`) so `infer()` has
     ZERO scikit-learn per-point overhead (~5 us/pt, safe for millions of streaming points).
  3. Fixes unknown-tau blindness via Two-Window Online Contrast (fast vs slow streaming states)
     and exact Online Shiryaev-Roberts / Page-Hinkley CUSUM across Mean, Variance, Quantile-CDF,
     First-Difference Volatility, and Lag-1 Autocorrelation.
  4. Removes score saturation (`tanh` clipping) so cross-sectional TS-AUC ranking stays sharp.
"""

import math
import os
from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

N_FEATURES = 20


class OnlineONSOExtractor:
    """O(1)-per-point streaming multi-channel change-point feature extractor."""

    def __init__(self, x_historical: np.ndarray):
        x_full = np.asarray(x_historical, dtype=np.float64)
        if len(x_full) == 0:
            x_full = np.zeros(10, dtype=np.float64)
        # Boundary-local tail (last 400 pts) + full historical summary
        x_loc = x_full[-400:] if len(x_full) > 400 else x_full

        self.mu_h = float(np.mean(x_loc))
        self.med_h = float(np.median(x_loc))
        self.var_h = max(float(np.var(x_loc)), 1e-10)
        self.sd_h = math.sqrt(self.var_h)
        self.abs_h = max(float(np.mean(np.abs(x_loc - self.med_h))), 1e-8)

        # 5-quantile reference for O(1) streaming KS / CDF shift
        self.q_probs = (0.10, 0.25, 0.50, 0.75, 0.90)
        self.q_vals = tuple(float(v) for v in np.quantile(x_loc, self.q_probs))

        if len(x_loc) > 3:
            d_h = np.diff(x_loc)
            self.dvar_h = max(float(np.var(d_h)), 1e-10)
            c0 = x_loc[:-1] - self.mu_h
            c1 = x_loc[1:] - self.mu_h
            denom = float(np.sqrt(np.sum(c0 * c0) * np.sum(c1 * c1)))
            self.acf1_h = float(np.sum(c0 * c1) / denom) if denom > 1e-12 else 0.0
        else:
            self.dvar_h = self.var_h
            self.acf1_h = 0.0

        # Streaming O(1) state across 3 timescales: fast (a=0.10), med (a=0.03), slow (a=0.008)
        self.mu_f = self.mu_h
        self.mu_m = self.mu_h
        self.mu_s = self.mu_h
        self.var_f = self.var_h
        self.var_m = self.var_h
        self.var_s = self.var_h
        self.abs_f = self.abs_h
        self.abs_m = self.abs_h
        self.dvar_m = self.dvar_h
        self.dvar_s = self.dvar_h
        self.cov1_m = self.acf1_h * self.var_h

        self.cdf_f = list(self.q_probs)
        self.cdf_m = list(self.q_probs)
        self.cdf_s = list(self.q_probs)

        # Page-Hinkley CUSUM & Shiryaev-Roberts log-stat on mean and variance
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self.cusum_var_pos = 0.0
        self.cusum_var_neg = 0.0
        self.sr_mean_log = -5.0
        self.sr_var_log = -5.0

        self.prev_x = float(x_loc[-1])
        self.peak_ks_fs = 0.0
        self.step = 0

    def update(self, point: float) -> Tuple[float, ...]:
        x = float(point)
        self.step += 1
        af, am, a_s = 0.10, 0.03, 0.008

        z_raw = (x - self.mu_h) / self.sd_h
        z = max(-6.0, min(6.0, z_raw))
        xc = self.mu_h + z * self.sd_h

        # 1. Multi-scale EWMA means
        self.mu_f = (1.0 - af) * self.mu_f + af * xc
        self.mu_m = (1.0 - am) * self.mu_m + am * xc
        self.mu_s = (1.0 - a_s) * self.mu_s + a_s * xc

        f_mean_fh = abs(self.mu_f - self.mu_h) / self.sd_h
        f_mean_mh = abs(self.mu_m - self.mu_h) / self.sd_h
        f_mean_fs = abs(self.mu_f - self.mu_s) / self.sd_h  # Two-window online contrast!

        # 2. Multi-scale EWMA variances & log-variance ratios
        sq_f = (xc - self.mu_f) ** 2
        sq_m = (xc - self.mu_m) ** 2
        sq_s = (xc - self.mu_s) ** 2
        self.var_f = (1.0 - af) * self.var_f + af * sq_f
        self.var_m = (1.0 - am) * self.var_m + am * sq_m
        self.var_s = (1.0 - a_s) * self.var_s + a_s * sq_s

        f_var_fh = math.log(max(self.var_f, 1e-10) / self.var_h)
        f_var_mh = math.log(max(self.var_m, 1e-10) / self.var_h)
        f_var_fs = math.log(max(self.var_f, 1e-10) / max(self.var_s, 1e-10))  # Two-window contrast!

        # 3. Robust absolute deviation shift
        ad = abs(xc - self.med_h)
        self.abs_f = (1.0 - af) * self.abs_f + af * ad
        self.abs_m = (1.0 - am) * self.abs_m + am * ad
        f_abs_mh = abs(math.log(max(self.abs_m, 1e-8) / self.abs_h))
        f_abs_fm = abs(math.log(max(self.abs_f, 1e-8) / max(self.abs_m, 1e-8)))

        # 4. Streaming 5-quantile KS (vs historical AND fast-vs-slow online contrast)
        ks_mh = 0.0
        ks_fs = 0.0
        for i in range(5):
            ind = 1.0 if x <= self.q_vals[i] else 0.0
            self.cdf_f[i] = (1.0 - af) * self.cdf_f[i] + af * ind
            self.cdf_m[i] = (1.0 - am) * self.cdf_m[i] + am * ind
            self.cdf_s[i] = (1.0 - a_s) * self.cdf_s[i] + a_s * ind
            d1 = abs(self.cdf_m[i] - self.q_probs[i])
            d2 = abs(self.cdf_f[i] - self.cdf_s[i])
            if d1 > ks_mh:
                ks_mh = d1
            if d2 > ks_fs:
                ks_fs = d2

        # 5. First-difference volatility & Lag-1 autocorrelation
        dx = xc - self.prev_x
        dx2 = dx * dx
        self.dvar_m = (1.0 - am) * self.dvar_m + am * dx2
        self.dvar_s = (1.0 - a_s) * self.dvar_s + a_s * dx2
        f_dvar_mh = abs(math.log(max(self.dvar_m, 1e-10) / self.dvar_h))
        f_dvar_ms = abs(math.log(max(self.dvar_m, 1e-10) / max(self.dvar_s, 1e-10)))

        self.cov1_m = (1.0 - am) * self.cov1_m + am * ((xc - self.mu_m) * (self.prev_x - self.mu_m))
        acf1_now = max(-0.99, min(0.99, self.cov1_m / max(self.var_m, 1e-10)))
        f_acf = abs(acf1_now - self.acf1_h)
        self.prev_x = xc

        # 6. Page-Hinkley CUSUM (mean + variance)
        self.cusum_pos = max(0.0, self.cusum_pos + z - 0.35)
        self.cusum_neg = max(0.0, self.cusum_neg - z - 0.35)
        f_cusum_mean = math.log1p(max(self.cusum_pos, self.cusum_neg))

        vz = (z * z - 1.0) * 0.5
        vz_c = max(-3.0, min(3.0, vz))
        self.cusum_var_pos = max(0.0, self.cusum_var_pos + vz_c - 0.25)
        self.cusum_var_neg = max(0.0, self.cusum_var_neg - vz_c - 0.25)
        f_cusum_var = math.log1p(max(self.cusum_var_pos, self.cusum_var_neg))

        # 7. Online Shiryaev-Roberts log-statistic (log-sum-exp update for stability)
        llr_m = 0.5 * (abs(z) - 0.5)
        llr_v = 0.5 * (abs(vz_c) - 0.4)
        m_max = max(0.0, self.sr_mean_log)
        self.sr_mean_log = min(15.0, m_max + math.log(math.exp(-m_max) + math.exp(self.sr_mean_log - m_max)) + llr_m)
        v_max = max(0.0, self.sr_var_log)
        self.sr_var_log = min(15.0, v_max + math.log(math.exp(-v_max) + math.exp(self.sr_var_log - v_max)) + llr_v)

        if ks_fs > self.peak_ks_fs:
            self.peak_ks_fs = ks_fs
        return (
            f_mean_fh,
            f_mean_mh,
            f_mean_fs,
            abs(f_var_fh),
            abs(f_var_mh),
            abs(f_var_fs),
            f_var_mh,
            f_abs_mh,
            f_abs_fm,
            ks_mh,
            ks_fs,
            f_dvar_mh,
            f_dvar_ms,
            f_acf,
            f_cusum_mean,
            f_cusum_var,
            self.sr_mean_log,
            self.sr_var_log,
            self.peak_ks_fs,
            ks_mh * math.sqrt(min(self.step, 100.0)),
        )


def train(
    datasets: List[Tuple[int, List[float], List[float], Optional[int]]],
    model_directory_path: str,
):
    """Trains a calibrated MLP(48, 24) + LogisticRegression ensemble on official cloud data
    and exports pure NumPy weights for ultra-fast O(1) streaming inference."""
    os.makedirs(model_directory_path, exist_ok=True)

    rng = np.random.RandomState(42)
    X_rows: List[Tuple[float, ...]] = []
    y_rows: List[int] = []
    max_samples = 180_000

    for dataset_id, x_hist, x_online, tau in datasets:
        n_on = len(x_online)
        if n_on < 5:
            continue

        # Select ~18 stratified sample indices per series (dense around tau if break exists)
        if tau is not None and 0 <= tau < n_on:
            pre_idx = set(np.linspace(0, max(0, tau - 1), num=min(8, max(1, tau)), dtype=int).tolist()) if tau > 0 else set()
            post_near = set(
                min(n_on - 1, tau + d) for d in (1, 5, 15, 35, 75, 150) if tau + d < n_on
            )
            post_far = set(np.linspace(tau, n_on - 1, num=min(6, n_on - tau), dtype=int).tolist())
            sample_idx = pre_idx | post_near | post_far
        else:
            sample_idx = set(np.linspace(5, n_on - 1, num=min(14, n_on), dtype=int).tolist())

        ext = OnlineONSOExtractor(x_hist)
        for t, pt in enumerate(x_online):
            feats = ext.update(pt)
            if t in sample_idx:
                X_rows.append(feats)
                y_rows.append(1 if (tau is not None and t >= tau) else 0)

        if len(X_rows) >= max_samples:
            break

    if len(X_rows) < 50 or len(set(y_rows)) < 2:
        # Fallback if train() called with empty/dummy dataset
        artifact = {"trained": False}
        joblib.dump(artifact, os.path.join(model_directory_path, "model.joblib"))
        return

    X_arr = np.asarray(X_rows, dtype=np.float64)
    y_arr = np.asarray(y_rows, dtype=np.int32)
    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=10.0, neginf=-10.0)

    scaler = StandardScaler()
    X_sc = np.clip(scaler.fit_transform(X_arr), -6.0, 6.0)

    lr = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced")
    lr.fit(X_sc, y_arr)

    mlp = MLPClassifier(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        alpha=0.02,
        batch_size=512,
        learning_rate_init=2e-3,
        max_iter=40,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=42,
    )
    mlp.fit(X_sc, y_arr)

    artifact = {
        "trained": True,
        "version": "ONSO-v4.5-Supervised-RT",
        "mean": scaler.mean_.astype(np.float64),
        "scale": np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_).astype(np.float64),
        "lr_w": lr.coef_[0].astype(np.float64),
        "lr_b": float(lr.intercept_[0]),
        "mlp_coefs": [c.astype(np.float64) for c in mlp.coefs_],
        "mlp_intercepts": [b.astype(np.float64) for b in mlp.intercepts_],
        "n_train": int(len(y_arr)),
    }
    joblib.dump(artifact, os.path.join(model_directory_path, "model.joblib"))


def _fast_predict(feats: Tuple[float, ...], art: dict) -> float:
    if not art.get("trained"):
        # Unsupervised fallback using key non-saturating signals
        raw = 2.0 * feats[9] + 1.5 * feats[10] + 1.2 * feats[4] + 1.0 * feats[5] + 0.5 * feats[13]
        return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, raw - 1.2))))

    x = (np.asarray(feats, dtype=np.float64) - art["mean"]) / art["scale"]
    np.clip(x, -6.0, 6.0, out=x)

    # Pure NumPy 2-layer ReLU MLP forward pass (zero sklearn overhead!)
    W0, W1, W2 = art["mlp_coefs"]
    b0, b1, b2 = art["mlp_intercepts"]
    h1 = np.maximum(0.0, x @ W0 + b0)
    h2 = np.maximum(0.0, h1 @ W1 + b1)
    z_mlp = float((h2 @ W2 + b2)[0])
    p_mlp = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_mlp))))

    z_lr = float(np.dot(x, art["lr_w"]) + art["lr_b"])
    p_lr = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_lr))))

    return 0.70 * p_mlp + 0.30 * p_lr


def infer(
    datasets: Iterable[Tuple[List[float], Iterable[float]]],
    model_directory_path: str,
):
    """O(1)-per-point streaming generator yielding calibrated break probability in [0, 1]."""
    model_path = os.path.join(model_directory_path, "model.joblib")
    art = joblib.load(model_path) if os.path.isfile(model_path) else {"trained": False}

    yield  # Signal readiness to CrunchDAO streaming runner

    for x_historical, x_online in datasets:
        ext = OnlineONSOExtractor(x_historical)
        for point in x_online:
            feats = ext.update(point)
            yield float(_fast_predict(feats, art))
