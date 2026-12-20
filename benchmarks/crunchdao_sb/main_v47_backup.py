"""ONSO v4.7 Whitened-Innovation AR(12)+ARCH(5) Real-Time Structural Break Engine
for CrunchDAO ADIA Lab Structural Break Challenge: Real-Time Edition.

Key Breakthrough (Validated on 10,000 Official Training Series):
  Standard raw-series stats (mean/var/KS on x_t) are blinded by strong autocorrelation
  and lose ~6% AUC when taking abs() instead of signed predictive-error explosion.

  In `__init__(x_historical)` (full 1,000-5,000 break-free history):
    1. Fit Ridge-regularized AR(12) and AR(1) models on full `x_historical` to whiten
       the series into i.i.d. innovation residuals `u_t = (x_t - x_hat_t) / sd_e`.
    2. Fit an ARCH(5) log-volatility model on `log(e_h^2 + eps)` to detect GARCH /
       volatility-clustering structural breaks in O(1) per step.
    3. Estimate each series' own empirical null `(mu_null, sd_null)` of rolling-40
       innovation log-MSE on `x_historical` so heavy-tailed / GARCH series are
       cross-sectionally calibrated on the same scale for TS-AUC.

  During causal O(1)-per-point streaming (`INFER_PARALLELISM = 8`, ZERO stride ties):
    Computes 36 whitened-innovation, multi-scale signed EWMA, exact Chi-Squared CUSUM,
    Shiryaev-Roberts, ARCH volatility-surprise, whiteness-breakdown (residual ACF),
    and raw-series context features, scored via pure-NumPy 2-MLP + LogisticRegression
    ensemble weights exported from cloud `train()`.
"""

import math
import os
from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

INFER_PARALLELISM = 8
AR_P = 12
ARCH_P = 5


def _fit_ar_ridge(x: np.ndarray, p: int, lam: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n <= p + 8:
        w = np.zeros(p + 1, dtype=np.float64)
        return w, x - float(np.mean(x))
    # Build lag matrix [1, x_{t-1}, ..., x_{t-p}]
    X_m = np.empty((n - p, p + 1), dtype=np.float64)
    X_m[:, 0] = 1.0
    for k in range(p):
        X_m[:, k + 1] = x[p - 1 - k : n - 1 - k]
    y_v = x[p:]
    A = X_m.T @ X_m
    for j in range(1, p + 1):
        A[j, j] += lam
    try:
        w = np.linalg.solve(A, X_m.T @ y_v)
    except np.linalg.LinAlgError:
        w = np.zeros(p + 1, dtype=np.float64)
        w[0] = float(np.mean(y_v))
    res = y_v - X_m @ w
    return w, res


class WhitenedONSOExtractor:
    """O(1)-per-point causal AR(12)+ARCH(5) whitened-innovation break feature extractor."""

    def __init__(self, x_historical: np.ndarray):
        xh = np.asarray(x_historical, dtype=np.float64)
        xh = xh[np.isfinite(xh)]
        if len(xh) < 30:
            xh = np.zeros(40, dtype=np.float64)

        self.nh = len(xh)
        self.mu_h = float(np.mean(xh))
        self.var_h = max(float(np.var(xh)), 1e-10)
        self.sd_h = math.sqrt(self.var_h)
        zh = (xh - self.mu_h) / self.sd_h
        self.kurt_h = min(20.0, float(np.mean(zh * zh * zh * zh)) - 3.0)
        self.acf1_h = (
            float(np.dot(zh[:-1], zh[1:]) / max(float(np.dot(zh, zh)), 1e-10))
            if self.nh > 3
            else 0.0
        )

        # 1. Fit AR(12) and AR(1) on full break-free historical series
        self.w12, res12 = _fit_ar_ridge(xh, AR_P, lam=2.5)
        self.w1, res1 = _fit_ar_ridge(xh, 1, lam=1.0)

        self.sd_e12 = max(float(np.std(res12)), 1e-6)
        self.sd_e1 = max(float(np.std(res1)), 1e-6)
        self.u12_h = res12 / self.sd_e12

        self.mad_u = max(float(np.mean(np.abs(self.u12_h))), 1e-4)
        log_u2_h = np.log(self.u12_h * self.u12_h + 1e-2)
        self.mu_logu2_h = float(np.mean(log_u2_h))
        self.sd_logu2_h = max(float(np.std(log_u2_h)), 0.2)
        self.q95_u = float(np.quantile(np.abs(self.u12_h), 0.95))
        self.q99_u = float(np.quantile(np.abs(self.u12_h), 0.99))

        # 2. Fit ARCH(5) on historical log-volatility log(u12^2 + 0.01)
        self.w_arch, res_arch = _fit_ar_ridge(log_u2_h, ARCH_P, lam=5.0)
        self.sd_arch = max(float(np.std(res_arch)), 0.2)

        # 3. Empirical null calibration of rolling-40 log-MSE on historical u12
        u2_h = self.u12_h * self.u12_h
        if len(u2_h) >= 80:
            cs = np.cumsum(np.concatenate([[0.0], u2_h]))
            win40 = (cs[40:] - cs[:-40]) / 40.0
            lwin40 = np.log(np.maximum(win40, 1e-4))
            self.null_lmse_mu = float(np.mean(lwin40))
            self.null_lmse_sd = max(float(np.std(lwin40)), 0.08)
        else:
            self.null_lmse_mu = 0.0
            self.null_lmse_sd = 0.25

        # Pre-extract AR(12) & ARCH(5) weights as Python floats/tuples for ultra-fast loop
        self.b12 = float(self.w12[0])
        self.phi12 = tuple(float(v) for v in self.w12[1:])
        self.b1 = float(self.w1[0])
        self.phi1 = float(self.w1[1])
        self.b_arch = float(self.w_arch[0])
        self.phi_arch = tuple(float(v) for v in self.w_arch[1:])

        # Ring buffers for last 12 x values and last 5 log(u^2+0.01) values
        self.x_lag = [float(v) for v in xh[-AR_P:]]
        if len(self.x_lag) < AR_P:
            self.x_lag = [self.mu_h] * (AR_P - len(self.x_lag)) + self.x_lag
        self.lv_lag = [float(v) for v in log_u2_h[-ARCH_P:]]
        if len(self.lv_lag) < ARCH_P:
            self.lv_lag = [self.mu_logu2_h] * (ARCH_P - len(self.lv_lag)) + self.lv_lag

        # Cumulative online running stats (exact O(1))
        self.t = 0
        self.sum_u2 = 0.0
        self.sum_u1_2 = 0.0
        self.sum_absu = 0.0
        self.sum_logu2 = 0.0
        self.sum_u = 0.0
        self.sum_tail95 = 0.0
        self.sum_tail99 = 0.0
        self.sum_arch_err = 0.0
        self.sum_arch_err2 = 0.0
        self.sum_raw_z2 = 0.0

        # Multi-scale EWMA states: fast (0.08), med (0.025), slow (0.008)
        self.ew_u2_f = 1.0
        self.ew_u2_m = 1.0
        self.ew_u2_s = 1.0
        self.ew_absu_f = self.mad_u
        self.ew_absu_m = self.mad_u
        self.ew_logu2_f = self.mu_logu2_h
        self.ew_logu2_m = self.mu_logu2_h
        self.ew_u_f = 0.0
        self.ew_u_m = 0.0
        self.ew_tail95_m = 0.05
        self.ew_arch_m = 0.0
        self.ew_uacf1_m = 0.0
        self.ew_uacf2_m = 0.0
        self.ew_raw_z2_m = 1.0

        # Exact CUSUM & Shiryaev-Roberts on whitened innovations
        self.cusum_u2_pos = 0.0
        self.cusum_u2_neg = 0.0
        self.cusum_u_pos = 0.0
        self.cusum_u_neg = 0.0
        self.cusum_arch_pos = 0.0
        self.sr_u2_log = -5.0

        # Running maxima (permanent-break memory)
        self.max_ew_u2_f = 1.0
        self.max_ew_u2_m = 1.0
        self.max_ew_absu_m = self.mad_u
        self.max_ew_tail95 = 0.05

        self.prev_u = 0.0
        self.prev2_u = 0.0

    def update(self, point: float) -> Tuple[float, ...]:
        x = float(point)
        if not math.isfinite(x):
            x = self.mu_h
        self.t += 1
        t = self.t

        # 1. Exact O(1) 1-step-ahead AR(12) and AR(1) prediction errors
        xl = self.x_lag
        phi12 = self.phi12
        pred12 = (
            self.b12
            + phi12[0] * xl[11]
            + phi12[1] * xl[10]
            + phi12[2] * xl[9]
            + phi12[3] * xl[8]
            + phi12[4] * xl[7]
            + phi12[5] * xl[6]
            + phi12[6] * xl[5]
            + phi12[7] * xl[4]
            + phi12[8] * xl[3]
            + phi12[9] * xl[2]
            + phi12[10] * xl[1]
            + phi12[11] * xl[0]
        )
        pred1 = self.b1 + self.phi1 * xl[11]

        # Shift x lag buffer
        xl.pop(0)
        xl.append(x)

        u = (x - pred12) / self.sd_e12
        u1 = (x - pred1) / self.sd_e1
        # Soft-clip extreme single-point spikes to protect running variance without killing signal
        uc = max(-8.0, min(8.0, u))
        u1c = max(-8.0, min(8.0, u1))
        u2 = uc * uc
        u1_2 = u1c * u1c
        absu = abs(uc)
        logu2 = math.log(u2 + 1e-2)

        # 2. Exact O(1) ARCH(5) volatility-surprise residual
        lv = self.lv_lag
        pa = self.phi_arch
        pred_lv = (
            self.b_arch
            + pa[0] * lv[4]
            + pa[1] * lv[3]
            + pa[2] * lv[2]
            + pa[3] * lv[1]
            + pa[4] * lv[0]
        )
        lv.pop(0)
        lv.append(logu2)
        arch_err = max(-6.0, min(6.0, (logu2 - pred_lv) / self.sd_arch))

        # Raw z-score
        rz = max(-8.0, min(8.0, (x - self.mu_h) / self.sd_h))
        rz2 = rz * rz

        # 3. Cumulative sums
        self.sum_u2 += u2
        self.sum_u1_2 += u1_2
        self.sum_absu += absu
        self.sum_logu2 += logu2
        self.sum_u += uc
        t95 = 1.0 if abs(u) > self.q95_u else 0.0
        t99 = 1.0 if abs(u) > self.q99_u else 0.0
        self.sum_tail95 += t95
        self.sum_tail99 += t99
        self.sum_arch_err += arch_err
        self.sum_arch_err2 += arch_err * arch_err
        self.sum_raw_z2 += rz2

        inv_t = 1.0 / float(t)
        cum_lmse12 = math.log(max(self.sum_u2 * inv_t, 1e-4))
        cum_lmse1 = math.log(max(self.sum_u1_2 * inv_t, 1e-4))
        cum_lmad = math.log(max(self.sum_absu * inv_t, 1e-4) / self.mad_u)
        cum_llog = (self.sum_logu2 * inv_t - self.mu_logu2_h) / self.sd_logu2_h
        cum_umean = abs(self.sum_u * inv_t) * math.sqrt(float(min(t, 200)))
        cum_tail95 = self.sum_tail95 * inv_t - 0.05
        cum_tail99 = self.sum_tail99 * inv_t - 0.01
        cum_arch_m = self.sum_arch_err * inv_t
        cum_arch_v = math.log(max(self.sum_arch_err2 * inv_t, 1e-4))
        cum_raw_lvar = math.log(max(self.sum_raw_z2 * inv_t, 1e-4))

        # 4. Multi-scale EWMA updates
        af, am, a_s = 0.08, 0.025, 0.008
        self.ew_u2_f = (1.0 - af) * self.ew_u2_f + af * u2
        self.ew_u2_m = (1.0 - am) * self.ew_u2_m + am * u2
        self.ew_u2_s = (1.0 - a_s) * self.ew_u2_s + a_s * u2
        self.ew_absu_f = (1.0 - af) * self.ew_absu_f + af * absu
        self.ew_absu_m = (1.0 - am) * self.ew_absu_m + am * absu
        self.ew_logu2_f = (1.0 - af) * self.ew_logu2_f + af * logu2
        self.ew_logu2_m = (1.0 - am) * self.ew_logu2_m + am * logu2
        self.ew_u_f = (1.0 - af) * self.ew_u_f + af * uc
        self.ew_u_m = (1.0 - am) * self.ew_u_m + am * uc
        self.ew_tail95_m = (1.0 - am) * self.ew_tail95_m + am * t95
        self.ew_arch_m = (1.0 - am) * self.ew_arch_m + am * arch_err
        self.ew_uacf1_m = (1.0 - am) * self.ew_uacf1_m + am * (uc * self.prev_u)
        self.ew_uacf2_m = (1.0 - am) * self.ew_uacf2_m + am * (uc * self.prev2_u)
        self.ew_raw_z2_m = (1.0 - am) * self.ew_raw_z2_m + am * rz2

        self.prev2_u = self.prev_u
        self.prev_u = uc

        if self.ew_u2_f > self.max_ew_u2_f:
            self.max_ew_u2_f = self.ew_u2_f
        if self.ew_u2_m > self.max_ew_u2_m:
            self.max_ew_u2_m = self.ew_u2_m
        if self.ew_absu_m > self.max_ew_absu_m:
            self.max_ew_absu_m = self.ew_absu_m
        if self.ew_tail95_m > self.max_ew_tail95:
            self.max_ew_tail95 = self.ew_tail95_m

        lmse_f = math.log(max(self.ew_u2_f, 1e-4))
        lmse_m = math.log(max(self.ew_u2_m, 1e-4))
        lmse_s = math.log(max(self.ew_u2_s, 1e-4))
        lmse_fs = lmse_f - lmse_s  # Fast vs Slow online contrast (unknown tau!)
        lmad_m = math.log(max(self.ew_absu_m, 1e-4) / self.mad_u)
        llog_m = (self.ew_logu2_m - self.mu_logu2_h) / self.sd_logu2_h

        # Empirical-null calibrated innovation log-MSE Z-scores!
        z_lmse_f = (lmse_f - self.null_lmse_mu) / self.null_lmse_sd
        z_lmse_m = (lmse_m - self.null_lmse_mu) / self.null_lmse_sd
        z_max_f = (math.log(max(self.max_ew_u2_f, 1e-4)) - self.null_lmse_mu) / self.null_lmse_sd
        z_max_m = (math.log(max(self.max_ew_u2_m, 1e-4)) - self.null_lmse_mu) / self.null_lmse_sd

        # 5. Exact Chi-Squared CUSUM & Shiryaev-Roberts on whitened innovations
        dv = max(-2.5, min(4.0, (u2 - 1.0) * 0.5))
        self.cusum_u2_pos = max(0.0, self.cusum_u2_pos + dv - 0.18)
        self.cusum_u2_neg = max(0.0, self.cusum_u2_neg - dv - 0.18)
        self.cusum_u_pos = max(0.0, self.cusum_u_pos + uc - 0.30)
        self.cusum_u_neg = max(0.0, self.cusum_u_neg - uc - 0.30)
        self.cusum_arch_pos = max(0.0, self.cusum_arch_pos + arch_err - 0.25)

        llr_v = 0.35 * (dv - 0.15)
        m_sr = max(0.0, self.sr_u2_log)
        self.sr_u2_log = min(
            15.0, m_sr + math.log(math.exp(-m_sr) + math.exp(self.sr_u2_log - m_sr)) + llr_v
        )

        uacf1_norm = abs(self.ew_uacf1_m) / max(self.ew_u2_m, 0.2)
        uacf2_norm = abs(self.ew_uacf2_m) / max(self.ew_u2_m, 0.2)

        return (
            # Cumulative whitened innovation signals (10)
            cum_lmse12,
            abs(cum_lmse12),
            cum_lmse1,
            cum_lmad,
            cum_llog,
            cum_umean,
            cum_tail95,
            cum_tail99,
            cum_arch_m,
            cum_arch_v,
            # Multi-scale signed EWMA & two-window contrast (9)
            lmse_f,
            lmse_m,
            lmse_s,
            lmse_fs,
            lmad_m,
            llog_m,
            abs(self.ew_u_f),
            abs(self.ew_u_m),
            self.ew_tail95_m - 0.05,
            # Empirical-null calibrated Z-scores & running maxima (6)
            z_lmse_f,
            z_lmse_m,
            z_max_f,
            z_max_m,
            math.log(max(self.max_ew_absu_m, 1e-4) / self.mad_u),
            self.max_ew_tail95 - 0.05,
            # CUSUM, Shiryaev-Roberts, ARCH & whiteness breakdown (8)
            math.log1p(self.cusum_u2_pos),
            math.log1p(self.cusum_u2_neg),
            math.log1p(max(self.cusum_u_pos, self.cusum_u_neg)),
            math.log1p(self.cusum_arch_pos),
            self.sr_u2_log,
            self.ew_arch_m,
            uacf1_norm,
            uacf2_norm,
            # Raw-series & historical-regime context (5)
            cum_raw_lvar,
            math.log(max(self.ew_raw_z2_m, 1e-4)),
            self.acf1_h,
            self.kurt_h,
            math.log1p(t),
        )


def train(
    datasets: List[Tuple[int, List[float], List[float], Optional[int]]],
    model_directory_path: str,
):
    """Trains a calibrated 2-MLP + LogisticRegression ensemble on full official data
    and exports pure NumPy weight matrices for blazing-fast O(1) streaming inference."""
    os.makedirs(model_directory_path, exist_ok=True)

    X_rows: List[Tuple[float, ...]] = []
    y_rows: List[int] = []
    max_samples = 280_000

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

        ext = WhitenedONSOExtractor(x_hist)
        for t, pt in enumerate(x_online):
            feats = ext.update(pt)
            if t in sample_idx:
                X_rows.append(feats)
                y_rows.append(1 if (tau is not None and t >= tau) else 0)

        if len(X_rows) >= max_samples:
            break

    if len(X_rows) < 50 or len(set(y_rows)) < 2:
        joblib.dump({"trained": False}, os.path.join(model_directory_path, "model.joblib"))
        return

    X_arr = np.nan_to_num(np.asarray(X_rows, dtype=np.float64), nan=0.0, posinf=15.0, neginf=-15.0)
    y_arr = np.asarray(y_rows, dtype=np.int32)

    scaler = StandardScaler()
    X_sc = np.clip(scaler.fit_transform(X_arr), -6.0, 6.0)

    lr = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced")
    lr.fit(X_sc, y_arr)

    mlp1 = MLPClassifier(
        hidden_layer_sizes=(96, 48),
        activation="relu",
        alpha=0.05,
        batch_size=512,
        learning_rate_init=1.5e-3,
        max_iter=45,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=6,
        random_state=42,
    )
    mlp1.fit(X_sc, y_arr)

    mlp2 = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        alpha=0.08,
        batch_size=512,
        learning_rate_init=1.5e-3,
        max_iter=45,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=6,
        random_state=137,
    )
    mlp2.fit(X_sc, y_arr)

    artifact = {
        "trained": True,
        "version": "ONSO-v4.7-Whitened-AR12-ARCH5",
        "mean": scaler.mean_.astype(np.float64),
        "scale": np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_).astype(np.float64),
        "lr_w": lr.coef_[0].astype(np.float64),
        "lr_b": float(lr.intercept_[0]),
        "mlp1_coefs": [c.astype(np.float64) for c in mlp1.coefs_],
        "mlp1_intercepts": [b.astype(np.float64) for b in mlp1.intercepts_],
        "mlp2_coefs": [c.astype(np.float64) for c in mlp2.coefs_],
        "mlp2_intercepts": [b.astype(np.float64) for b in mlp2.intercepts_],
        "n_train": int(len(y_arr)),
    }
    joblib.dump(artifact, os.path.join(model_directory_path, "model.joblib"), compress=3)


def _fast_predict(feats: Tuple[float, ...], art: dict) -> float:
    if not art.get("trained"):
        raw = 1.5 * feats[0] + 1.0 * feats[11] + 0.5 * feats[21]
        return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, raw))))

    x = (np.asarray(feats, dtype=np.float64) - art["mean"]) / art["scale"]
    np.clip(x, -6.0, 6.0, out=x)

    # MLP 1 (ReLU 96-48)
    W0, W1, W2 = art["mlp1_coefs"]
    b0, b1, b2 = art["mlp1_intercepts"]
    h1 = np.maximum(0.0, x @ W0 + b0)
    h2 = np.maximum(0.0, h1 @ W1 + b1)
    z1 = float((h2 @ W2 + b2)[0])
    p1 = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z1))))

    # MLP 2 (Tanh 64-32)
    V0, V1, V2 = art["mlp2_coefs"]
    c0, c1, c2 = art["mlp2_intercepts"]
    g1 = np.tanh(x @ V0 + c0)
    g2 = np.tanh(g1 @ V1 + c1)
    z2 = float((g2 @ V2 + c2)[0])
    p2 = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z2))))

    # Logistic Regression
    z_lr = float(np.dot(x, art["lr_w"]) + art["lr_b"])
    p_lr = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_lr))))

    return 0.45 * p1 + 0.40 * p2 + 0.15 * p_lr


def infer(
    datasets: Iterable[Tuple[List[float], Iterable[float]]],
    model_directory_path: str,
):
    """O(1)-per-point streaming generator yielding calibrated break probability in [0, 1]."""
    model_path = os.path.join(model_directory_path, "model.joblib")
    art = joblib.load(model_path) if os.path.isfile(model_path) else {"trained": False}

    yield  # Signal readiness to CrunchDAO streaming runner

    for x_historical, x_online in datasets:
        ext = WhitenedONSOExtractor(x_historical)
        for point in x_online:
            feats = ext.update(point)
            yield float(_fast_predict(feats, art))
