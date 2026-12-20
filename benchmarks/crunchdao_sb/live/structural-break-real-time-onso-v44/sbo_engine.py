"""SBO v2.0 / ONSO v6.0-CPU Core Engine: DGPRegimeProfiler & ACHEvidenceEngine.

Pure NumPy + Python math implementation (zero sklearn dependency) for O(1)
causal real-time structural break profiling and 54-dim ACH evidence extraction:
  - Full v5.0 38-dim whitened AR(12) + ARCH(5) + CUSUM/SR + Empirical-Null core
  - Non-Linear AR(3) (quadratic/abs/interaction) predictive residual channel (+4)
  - 4-Level Dyadic Haar Wavelet multi-octave bandpass log-energy ratios (+8)
  - Exact O(1) Rolling-20 Local Volatility distribution shift channel (+4)
"""

import math
from typing import Dict, Tuple

import numpy as np

AR_P = 12
ARCH_P = 5
REGIME_NAMES: Tuple[str, ...] = (
    "R1_LINEAR_AR",
    "R2_GARCH_VOL",
    "R3_HEAVY_TAIL",
    "R4_WEAK_NOISE",
)
SOFTMAX_TEMP = 0.7


def fit_ar_ridge(x: np.ndarray, p: int, lam: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Ridge-regularized AR(p) model via closed-form normal equations."""
    n = len(x)
    if n <= p + 8:
        w = np.zeros(p + 1, dtype=np.float64)
        mu = float(np.mean(x)) if n > 0 else 0.0
        w[0] = mu
        return w, x - mu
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


def fit_nlar_ridge(x: np.ndarray, lam: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 7-param Non-Linear AR(3): [1, x_{t-1}, x_{t-2}, x_{t-3}, x_{t-1}^2, |x_{t-1}|, x_{t-1}*x_{t-2}]."""
    n = len(x)
    if n <= 12:
        w = np.zeros(7, dtype=np.float64)
        mu = float(np.mean(x)) if n > 0 else 0.0
        w[0] = mu
        return w, x - mu
    x1 = np.clip(x[2:-1], -6.0, 6.0)
    x2 = np.clip(x[1:-2], -6.0, 6.0)
    x3 = np.clip(x[0:-3], -6.0, 6.0)
    X_m = np.column_stack([np.ones(n - 3), x1, x2, x3, x1 * x1, np.abs(x1), x1 * x2])
    y_v = x[3:]
    A = X_m.T @ X_m
    for j in range(1, 7):
        A[j, j] += lam
    try:
        w = np.linalg.solve(A, X_m.T @ y_v)
    except np.linalg.LinAlgError:
        w = np.zeros(7, dtype=np.float64)
        w[0] = float(np.mean(y_v))
    res = y_v - X_m @ w
    return w, res


def _acf_lag(z: np.ndarray, lag: int) -> float:
    n = len(z)
    if n <= lag + 2:
        return 0.0
    a = z[:-lag]
    b = z[lag:]
    denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _hist_haar_var(x: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute historical variance of sliding 4-level Haar wavelet detail filters."""
    n = len(x)
    if n < 20:
        v = max(float(np.var(x)), 1e-6)
        return (v, v, v, v)
    # Level 1: (x[t] - x[t-1]) / sqrt(2)
    d1 = (x[1:] - x[:-1]) * 0.70710678
    # Level 2: ((x[t]+x[t-1]) - (x[t-2]+x[t-3])) / 2
    s2 = x[1:] + x[:-1]
    d2 = (s2[2:] - s2[:-2]) * 0.5
    # Level 3: (sum4_now - sum4_prev) / sqrt(8)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    s4 = cs[4:] - cs[:-4]
    d3 = (s4[4:] - s4[:-4]) * 0.35355339
    # Level 4: (sum8_now - sum8_prev) / 4
    s8 = cs[8:] - cs[:-8]
    d4 = (s8[8:] - s8[:-8]) * 0.25
    return (
        max(float(np.mean(d1 * d1)), 1e-8),
        max(float(np.mean(d2 * d2)), 1e-8),
        max(float(np.mean(d3 * d3)), 1e-8),
        max(float(np.mean(d4 * d4)), 1e-8),
    )


class DGPRegimeProfiler:
    """Profiles break-free `x_historical` into 4 soft SBO DGP regimes and baseline parameters."""

    def __init__(self, x_historical: np.ndarray):
        raw = np.asarray(x_historical, dtype=np.float64)
        xh = raw[np.isfinite(raw)]
        degenerate = len(xh) < 30 or float(np.var(xh)) < 1e-10

        if degenerate:
            self.nh = len(xh)
            self.mu_h = float(np.mean(xh)) if len(xh) > 0 else 0.0
            self.var_h = 1.0
            self.sd_h = 1.0
            self.acf1_h = 0.0
            self.acf2_h = 0.0
            self.arch1_h = 0.0
            self.r2_ar = 0.0
            self.r2_arch = 0.0
            self.skew_h = 0.0
            self.kurt_h = 0.0
            self.w12 = np.zeros(AR_P + 1, dtype=np.float64)
            self.w12[0] = self.mu_h
            self.sd_e12 = 1.0
            self.w1 = np.zeros(2, dtype=np.float64)
            self.w1[0] = self.mu_h
            self.sd_e1 = 1.0
            self.w_nl = np.zeros(7, dtype=np.float64)
            self.w_nl[0] = self.mu_h
            self.sd_enl = 1.0
            self.w_arch = np.zeros(ARCH_P + 1, dtype=np.float64)
            self.sd_arch = 1.0
            self.mad_u = 0.7979
            self.mu_logu2_h = -1.27
            self.sd_logu2_h = 1.5
            self.q95_u = 1.96
            self.q99_u = 2.58
            self.q_u5 = (-1.2816, -0.6745, 0.0, 0.6745, 1.2816)
            self.null_lmse_mu = 0.0
            self.null_lmse_sd = 0.25
            self.du2_h = 2.0
            self.haar_v = (1.0, 1.0, 1.0, 1.0)
            self.rsd_mean_h = 1.0
            self.rsd_q90_h = 1.3
            self.sn_u2 = 1.5
            self.sn_absu = 0.8
            self.qfs_mu_h = 0.0
            self.sn_qfs = 2.0
            self.uh_sorted = np.linspace(-2.5, 2.5, 64, dtype=np.float64)
            self.uha_sorted = np.linspace(0.0, 2.5, 64, dtype=np.float64)
            self.x_tail20 = [self.mu_h] * 20
            self.lv_tail5 = [self.mu_logu2_h] * ARCH_P
            self.regime_probs = (0.05, 0.05, 0.05, 0.85)
            self.dominant_regime = "R4_WEAK_NOISE"
            return

        self.nh = len(xh)
        self.mu_h = float(np.mean(xh))
        self.var_h = max(float(np.var(xh)), 1e-10)
        self.sd_h = math.sqrt(self.var_h)
        zh = (xh - self.mu_h) / self.sd_h
        zh2 = zh * zh
        self.skew_h = float(np.mean(zh2 * zh))
        self.kurt_h = min(20.0, float(np.mean(zh2 * zh2)) - 3.0)
        self.acf1_h = _acf_lag(zh, 1)
        self.acf2_h = _acf_lag(zh, 2)

        # 1. Fit AR(12), AR(1), and Non-Linear AR(3) on full historical segment
        self.w12, res12 = fit_ar_ridge(xh, AR_P, lam=2.5)
        self.w1, res1 = fit_ar_ridge(xh, 1, lam=1.0)
        self.w_nl, res_nl = fit_nlar_ridge(xh, lam=3.0)
        self.sd_e12 = max(float(np.std(res12)), 1e-6)
        self.sd_e1 = max(float(np.std(res1)), 1e-6)
        self.sd_enl = max(float(np.std(res_nl)), 1e-6)
        u12_h = res12 / self.sd_e12

        var_y = max(float(np.var(xh[AR_P:])), 1e-10)
        r2_ar = max(0.0, 1.0 - float(np.var(res12)) / var_y)

        # 2. Fit ARCH(5) on historical innovation log-volatility
        u2_h = u12_h * u12_h
        self.arch1_h = _acf_lag(u2_h - float(np.mean(u2_h)), 1)
        log_u2_h = np.log(u2_h + 1e-2)
        self.mu_logu2_h = float(np.mean(log_u2_h))
        self.sd_logu2_h = max(float(np.std(log_u2_h)), 0.2)
        self.w_arch, res_arch = fit_ar_ridge(log_u2_h, ARCH_P, lam=5.0)
        self.sd_arch = max(float(np.std(res_arch)), 0.2)

        var_lv = max(float(np.var(log_u2_h[ARCH_P:])), 1e-10)
        r2_arch = max(0.0, 1.0 - float(np.var(res_arch)) / var_lv)
        self.r2_ar = r2_ar
        self.r2_arch = r2_arch

        # 3. Haar wavelet 4-level energies & Rolling-20 local volatility baseline
        self.haar_v = _hist_haar_var(xh)
        n20 = (self.nh // 20) * 20
        if n20 >= 40:
            rsds = np.std(xh[:n20].reshape(-1, 20), axis=1)
            self.rsd_mean_h = max(float(np.mean(rsds)), 1e-6)
            self.rsd_q90_h = max(float(np.quantile(rsds, 0.90)), 1e-6)
        else:
            self.rsd_mean_h = self.sd_h
            self.rsd_q90_h = self.sd_h * 1.3

        # 4. Robust innovation & empirical null references
        self.mad_u = max(float(np.mean(np.abs(u12_h))), 1e-4)
        self.q95_u = float(np.quantile(np.abs(u12_h), 0.95))
        self.q99_u = float(np.quantile(np.abs(u12_h), 0.99))
        self.q_u5 = tuple(float(v) for v in np.quantile(u12_h, (0.10, 0.25, 0.50, 0.75, 0.90)))
        self.du2_h = max(float(np.mean(np.diff(u12_h) ** 2)), 0.1) if len(u12_h) > 3 else 2.0
        # Subsampled 256-pt sorted empirical CDF tables for O(log 256) = 8-step exact rank lookup!
        q_grid256 = np.linspace(0.002, 0.998, 256, dtype=np.float64)
        self.uh_sorted = np.quantile(u12_h, q_grid256)
        self.uha_sorted = np.quantile(np.abs(u12_h), q_grid256)

        # Shao & Zhang (2025/2026) Historical Self-Normalization (SN) denominators
        def _sn_denom(s: np.ndarray) -> float:
            m = len(s)
            if m < 16:
                return 1.0
            cs = np.cumsum(s - float(np.mean(s)))
            return max(float(np.sqrt(np.mean(cs * cs) / float(m))), 1e-4)

        u12_c = np.clip(u12_h, -8.0, 8.0)
        self.sn_u2 = _sn_denom(u12_c * u12_c)
        self.sn_absu = _sn_denom(np.abs(u12_c))
        # Horvath-Trapani-Wang (2025) GARCH(1,1) Quasi-Fisher Score baseline
        qfs_h = (u12_c[1:] ** 2 - 1.0) * (u12_c[:-1] ** 2)
        self.qfs_mu_h = float(np.mean(qfs_h)) if len(qfs_h) > 5 else 0.0
        self.sn_qfs = _sn_denom(qfs_h) if len(qfs_h) > 16 else 2.0

        if len(u2_h) >= 80:
            cs = np.cumsum(np.concatenate([[0.0], u2_h]))
            win40 = (cs[40:] - cs[:-40]) / 40.0
            lwin40 = np.log(np.maximum(win40, 1e-4))
            self.null_lmse_mu = float(np.mean(lwin40))
            self.null_lmse_sd = max(float(np.std(lwin40)), 0.08)
        else:
            self.null_lmse_mu = 0.0
            self.null_lmse_sd = 0.25

        self.x_tail20 = [float(v) for v in xh[-20:]]
        self.lv_tail5 = [float(v) for v in log_u2_h[-ARCH_P:]]

        # 5. Soft SBO DGP regime membership vector
        s_ar = max(0.0, (r2_ar - 0.05) / 0.15) + max(0.0, (abs(self.acf1_h) - 0.18) / 0.25)
        s_garch = max(0.0, (r2_arch - 0.03) / 0.10) + max(0.0, (self.arch1_h - 0.08) / 0.15)
        u12_kurt = min(30.0, float(np.mean((u12_h ** 4))) - 3.0)
        u12_skew = float(np.mean(u12_h ** 3))
        s_heavy = max(0.0, (u12_kurt - 1.5) / 3.0) + max(0.0, (abs(u12_skew) - 0.5) / 1.0)
        s_noise = max(0.2, 1.5 - 0.6 * (s_ar + s_garch + s_heavy))

        logits = np.array([s_ar, s_garch, s_heavy, s_noise], dtype=np.float64) / SOFTMAX_TEMP
        logits = logits - float(np.max(logits))
        exps = np.exp(logits)
        probs = exps / float(np.sum(exps))
        self.regime_probs = (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))
        self.dominant_regime = REGIME_NAMES[int(np.argmax(probs))]


N_FEATURES = 63
HYPOTHESIS_SLICES: Dict[str, slice] = {
    "H1_LEVEL_BREAK": slice(0, 4),
    "H2_SCALE_TAIL_BREAK": slice(4, 24),
    "H3_DYNAMICS_BREAK": slice(24, 42),
    "H4_VOL_STRUCTURE_BREAK": slice(42, 54),
    "H5_SHAPE_DISTORTION": slice(54, 61),
    "CONTEXT": slice(61, 63),
}


class ACHEvidenceEngine:
    """O(1)-per-point causal 54-dim ACH evidence extractor (AR12 + NL-AR3 + ARCH5 + Haar4 + Roll20Vol)."""

    def __init__(self, x_historical: np.ndarray):
        p = DGPRegimeProfiler(x_historical)
        self.profiler = p

        self.mu_h = p.mu_h
        self.var_h = p.var_h
        self.sd_h = p.sd_h
        self.acf1_h = p.acf1_h
        self.kurt_h = p.kurt_h
        self.sd_e12 = p.sd_e12
        self.sd_e1 = p.sd_e1
        self.sd_enl = p.sd_enl
        self.mad_u = p.mad_u
        self.mu_logu2_h = p.mu_logu2_h
        self.sd_logu2_h = p.sd_logu2_h
        self.q95_u = p.q95_u
        self.q99_u = p.q99_u
        self.null_lmse_mu = p.null_lmse_mu
        self.null_lmse_sd = p.null_lmse_sd
        self.hv1, self.hv2, self.hv3, self.hv4 = p.haar_v
        self.rsd_mean_h = p.rsd_mean_h
        self.rsd_q90_h = p.rsd_q90_h
        self.sn_u2 = p.sn_u2
        self.sn_absu = p.sn_absu
        self.qfs_mu_h = p.qfs_mu_h
        self.sn_qfs = p.sn_qfs
        self.uh_sorted = p.uh_sorted
        self.uha_sorted = p.uha_sorted
        self.n_cdf = float(len(self.uh_sorted))

        self.b12 = float(p.w12[0])
        self.phi12 = tuple(float(v) for v in p.w12[1:])
        self.b1 = float(p.w1[0])
        self.phi1 = float(p.w1[1])
        self.wnl = tuple(float(v) for v in p.w_nl)
        self.b_arch = float(p.w_arch[0])
        self.phi_arch = tuple(float(v) for v in p.w_arch[1:])
        self.sd_arch = p.sd_arch

        # 20-element ring buffer for AR(12), NL-AR(3), Haar(16), and Rolling-20 Vol!
        self.x_buf = list(p.x_tail20)
        self.r20_sum = float(sum(self.x_buf))
        self.r20_sum2 = float(sum(v * v for v in self.x_buf))
        self.lv_lag = list(p.lv_tail5)

        # Cumulative O(1) accumulators
        self.t = 0
        self.sum_u = 0.0
        self.sum_u2 = 0.0
        self.sum_u1_2 = 0.0
        self.sum_unl2 = 0.0
        self.sum_absu = 0.0
        self.sum_logu2 = 0.0
        self.sum_raw_z2 = 0.0
        self.sum_tail95 = 0.0
        self.sum_tail99 = 0.0
        self.sum_arch_err = 0.0
        self.sum_arch_err2 = 0.0
        self.sum_hd1 = 0.0
        self.sum_hd2 = 0.0
        self.sum_hd3 = 0.0
        self.sum_hd4 = 0.0
        self.sum_rsd = 0.0
        self.sum_rua = 0.0
        self.sum_ru = 0.0
        self.sum_ru2 = 0.0
        self.cs_rua = 0.0
        self.cs_rua_max = 0.0
        self.sn_cs_u2 = 0.0
        self.sn_cs_u2_max = 0.0
        self.sn_cs_absu = 0.0
        self.sn_cs_qfs = 0.0
        self.prev_u2_val = 1.0

        # Multi-scale EWMA states
        self.ew_u_f = 0.0
        self.ew_u_m = 0.0
        self.ew_raw_z2_m = 1.0
        self.ew_u2_f = 1.0
        self.ew_u2_m = 1.0
        self.ew_u2_s = 1.0
        self.ew_unl2_f = 1.0
        self.ew_unl2_m = 1.0
        self.ew_absu_m = self.mad_u
        self.ew_logu2_m = self.mu_logu2_h
        self.ew_uacf1_m = 0.0
        self.ew_uacf2_m = 0.0
        self.ew_arch_m = 0.0
        self.ew_tail95_m = 0.05
        self.ew_hd1 = self.hv1
        self.ew_hd2 = self.hv2
        self.ew_hd3 = self.hv3
        self.ew_hd4 = self.hv4
        self.ew_rsd_m = self.rsd_mean_h
        self.max_rsd = self.rsd_mean_h
        self.ew_rua_f = 0.5
        self.ew_rua_m = 0.5
        self.ew_ru_ext05 = 0.10

        # CUSUM & Shiryaev-Roberts
        self.cusum_u_pos = 0.0
        self.cusum_u_neg = 0.0
        self.cusum_u2_pos = 0.0
        self.cusum_u2_neg = 0.0
        self.cusum_arch_pos = 0.0
        self.sr_u2_log = -5.0
        self.max_ew_u2_f = 1.0
        self.max_ew_u2_m = 1.0
        self.max_ew_absu_m = self.mad_u
        self.max_ew_tail95 = 0.05

        self.prev_u = 0.0
        self.prev2_u = 0.0
        self.last_feats: Tuple[float, ...] = (0.0,) * N_FEATURES
        self.last_v7_micro: np.ndarray = np.zeros(12, dtype=np.float32)

    def update(self, point: float) -> Tuple[float, ...]:
        x = float(point)
        if not math.isfinite(x):
            x = self.mu_h
        self.t += 1
        t = self.t

        # 1. Exact O(1) AR(12), AR(1), and Non-Linear AR(3) prediction errors
        xb = self.x_buf
        x1 = xb[19]
        x2 = xb[18]
        x3 = xb[17]
        phi12 = self.phi12
        pred12 = (
            self.b12
            + phi12[0] * x1
            + phi12[1] * x2
            + phi12[2] * x3
            + phi12[3] * xb[16]
            + phi12[4] * xb[15]
            + phi12[5] * xb[14]
            + phi12[6] * xb[13]
            + phi12[7] * xb[12]
            + phi12[8] * xb[11]
            + phi12[9] * xb[10]
            + phi12[10] * xb[9]
            + phi12[11] * xb[8]
        )
        pred1 = self.b1 + self.phi1 * x1
        x1c = max(-6.0, min(6.0, x1))
        x2c = max(-6.0, min(6.0, x2))
        x3c = max(-6.0, min(6.0, x3))
        wnl = self.wnl
        pred_nl = (
            wnl[0]
            + wnl[1] * x1c
            + wnl[2] * x2c
            + wnl[3] * x3c
            + wnl[4] * (x1c * x1c)
            + wnl[5] * abs(x1c)
            + wnl[6] * (x1c * x2c)
        )

        # Update 20-element ring buffer + Rolling-20 exact variance
        old_x = xb.pop(0)
        xb.append(x)
        self.r20_sum += x - old_x
        self.r20_sum2 += x * x - old_x * old_x
        r20_mu = self.r20_sum * 0.05
        r20_sd = math.sqrt(max(self.r20_sum2 * 0.05 - r20_mu * r20_mu, 1e-10))

        # 2. 4-Level Dyadic Haar Wavelet detail energies (exact O(1) on xb[4..19]!)
        d1 = (xb[19] - xb[18]) * 0.70710678
        d2 = ((xb[19] + xb[18]) - (xb[17] + xb[16])) * 0.5
        s4_a = xb[19] + xb[18] + xb[17] + xb[16]
        s4_b = xb[15] + xb[14] + xb[13] + xb[12]
        d3 = (s4_a - s4_b) * 0.35355339
        s8_a = s4_a + s4_b
        s8_b = xb[11] + xb[10] + xb[9] + xb[8] + xb[7] + xb[6] + xb[5] + xb[4]
        d4 = (s8_a - s8_b) * 0.25
        hd1 = min(64.0 * self.hv1, d1 * d1)
        hd2 = min(64.0 * self.hv2, d2 * d2)
        hd3 = min(64.0 * self.hv3, d3 * d3)
        hd4 = min(64.0 * self.hv4, d4 * d4)

        u = (x - pred12) / self.sd_e12
        u1 = (x - pred1) / self.sd_e1
        unl = (x - pred_nl) / self.sd_enl
        uc = max(-8.0, min(8.0, u))
        u1c = max(-8.0, min(8.0, u1))
        unlc = max(-8.0, min(8.0, unl))
        u2 = uc * uc
        u1_2 = u1c * u1c
        unl2 = unlc * unlc
        absu = abs(uc)
        logu2 = math.log(u2 + 1e-2)

        # 3. Exact O(1) ARCH(5) log-volatility surprise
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

        rz = max(-8.0, min(8.0, (x - self.mu_h) / self.sd_h))
        rz2 = rz * rz

        # 4. Cumulative sums
        self.sum_u += uc
        self.sum_u2 += u2
        self.sum_u1_2 += u1_2
        self.sum_unl2 += unl2
        self.sum_absu += absu
        self.sum_logu2 += logu2
        self.sum_raw_z2 += rz2
        t95 = 1.0 if abs(u) > self.q95_u else 0.0
        t99 = 1.0 if abs(u) > self.q99_u else 0.0
        self.sum_tail95 += t95
        self.sum_tail99 += t99
        self.sum_arch_err += arch_err
        self.sum_arch_err2 += arch_err * arch_err
        self.sum_hd1 += hd1
        self.sum_hd2 += hd2
        self.sum_hd3 += hd3
        self.sum_hd4 += hd4
        self.sum_rsd += r20_sd

        # Champion Non-Parametric Empirical Rank Transforms: F_h(u) & F_h(|u|) in O(log 256)!
        ru = float(np.searchsorted(self.uh_sorted, u, side="right")) / self.n_cdf
        rua = float(np.searchsorted(self.uha_sorted, abs(u), side="right")) / self.n_cdf
        self.sum_rua += rua
        self.sum_ru += ru
        self.sum_ru2 += ru * ru
        self.cs_rua = max(0.0, self.cs_rua + (rua - 0.52))
        if self.cs_rua > self.cs_rua_max:
            self.cs_rua_max = self.cs_rua

        # Shao & Zhang Historical Self-Normalized (SN) CUSUM + HTW GARCH Quasi-Fisher Score
        self.sn_cs_u2 += (u2 - 1.0)
        if self.sn_cs_u2 > self.sn_cs_u2_max:
            self.sn_cs_u2_max = self.sn_cs_u2
        self.sn_cs_absu += (absu - self.mad_u)
        qfs_t = (u2 - 1.0) * self.prev_u2_val
        self.sn_cs_qfs += (qfs_t - self.qfs_mu_h)
        self.prev_u2_val = u2
        inv_sqrt_t = 1.0 / math.sqrt(float(t))
        sn_cusum_u2 = max(-10.0, min(15.0, self.sn_cs_u2 * inv_sqrt_t / self.sn_u2))
        sn_max_u2 = max(-10.0, min(15.0, self.sn_cs_u2_max * inv_sqrt_t / self.sn_u2))
        sn_cusum_absu = max(-10.0, min(15.0, self.sn_cs_absu * inv_sqrt_t / self.sn_absu))
        htw_garch_qfs = max(-10.0, min(15.0, self.sn_cs_qfs * inv_sqrt_t / self.sn_qfs))

        inv_t = 1.0 / float(t)
        cum_umean = abs(self.sum_u * inv_t) * math.sqrt(float(min(t, 200)))
        cum_lmse12 = math.log(max(self.sum_u2 * inv_t, 1e-4))
        cum_lmse1 = math.log(max(self.sum_u1_2 * inv_t, 1e-4))
        cum_nl_lmse = math.log(max(self.sum_unl2 * inv_t, 1e-4))
        cum_lmad = math.log(max(self.sum_absu * inv_t, 1e-4) / self.mad_u)
        cum_llog = (self.sum_logu2 * inv_t - self.mu_logu2_h) / self.sd_logu2_h
        cum_raw_lvar = math.log(max(self.sum_raw_z2 * inv_t, 1e-4))
        cum_tail95 = self.sum_tail95 * inv_t - 0.05
        cum_tail99 = self.sum_tail99 * inv_t - 0.01
        cum_arch_m = self.sum_arch_err * inv_t
        cum_arch_v = math.log(max(self.sum_arch_err2 * inv_t, 1e-4))

        cum_lhd1 = math.log(max(self.sum_hd1 * inv_t, 1e-8) / self.hv1)
        cum_lhd2 = math.log(max(self.sum_hd2 * inv_t, 1e-8) / self.hv2)
        cum_lhd3 = math.log(max(self.sum_hd3 * inv_t, 1e-8) / self.hv3)
        cum_lhd4 = math.log(max(self.sum_hd4 * inv_t, 1e-8) / self.hv4)
        cum_lrsd = math.log(max(self.sum_rsd * inv_t, 1e-6) / self.rsd_mean_h)

        # 5. Multi-scale EWMA states
        af, am, a_s = 0.08, 0.025, 0.008
        self.ew_u_f = (1.0 - af) * self.ew_u_f + af * uc
        self.ew_u_m = (1.0 - am) * self.ew_u_m + am * uc
        self.ew_raw_z2_m = (1.0 - am) * self.ew_raw_z2_m + am * rz2
        self.ew_u2_f = (1.0 - af) * self.ew_u2_f + af * u2
        self.ew_u2_m = (1.0 - am) * self.ew_u2_m + am * u2
        self.ew_u2_s = (1.0 - a_s) * self.ew_u2_s + a_s * u2
        self.ew_unl2_f = (1.0 - af) * self.ew_unl2_f + af * unl2
        self.ew_unl2_m = (1.0 - am) * self.ew_unl2_m + am * unl2
        self.ew_absu_m = (1.0 - am) * self.ew_absu_m + am * absu
        self.ew_logu2_m = (1.0 - am) * self.ew_logu2_m + am * logu2
        self.ew_uacf1_m = (1.0 - am) * self.ew_uacf1_m + am * (uc * self.prev_u)
        self.ew_uacf2_m = (1.0 - am) * self.ew_uacf2_m + am * (uc * self.prev2_u)
        self.ew_arch_m = (1.0 - am) * self.ew_arch_m + am * arch_err
        self.ew_tail95_m = (1.0 - am) * self.ew_tail95_m + am * t95
        self.ew_hd1 = (1.0 - am) * self.ew_hd1 + am * hd1
        self.ew_hd2 = (1.0 - am) * self.ew_hd2 + am * hd2
        self.ew_hd3 = (1.0 - am) * self.ew_hd3 + am * hd3
        self.ew_hd4 = (1.0 - am) * self.ew_hd4 + am * hd4
        self.ew_rsd_m = (1.0 - am) * self.ew_rsd_m + am * r20_sd
        self.ew_rua_f = (1.0 - af) * self.ew_rua_f + af * rua
        self.ew_rua_m = (1.0 - am) * self.ew_rua_m + am * rua
        ru_ext = 1.0 if (ru < 0.05 or ru > 0.95) else 0.0
        self.ew_ru_ext05 = (1.0 - am) * self.ew_ru_ext05 + am * ru_ext
        if r20_sd > self.max_rsd:
            self.max_rsd = r20_sd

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
        lmse_fs = lmse_f - lmse_s
        lmad_m = math.log(max(self.ew_absu_m, 1e-4) / self.mad_u)
        llog_m = (self.ew_logu2_m - self.mu_logu2_h) / self.sd_logu2_h
        z_lmse_f = (lmse_f - self.null_lmse_mu) / self.null_lmse_sd
        z_lmse_m = (lmse_m - self.null_lmse_mu) / self.null_lmse_sd
        z_max_f = (math.log(max(self.max_ew_u2_f, 1e-4)) - self.null_lmse_mu) / self.null_lmse_sd
        z_max_m = (math.log(max(self.max_ew_u2_m, 1e-4)) - self.null_lmse_mu) / self.null_lmse_sd

        # 6. CUSUM & Shiryaev-Roberts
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

        feats = (
            # H1_LEVEL_BREAK (4)
            cum_umean,
            abs(self.ew_u_f),
            abs(self.ew_u_m),
            math.log1p(max(self.cusum_u_pos, self.cusum_u_neg)),
            # H2_SCALE_TAIL_BREAK (17)
            cum_lmse12,
            abs(cum_lmse12),
            cum_lmad,
            cum_llog,
            lmse_f,
            lmse_m,
            lmse_s,
            lmse_fs,
            lmad_m,
            llog_m,
            z_lmse_f,
            z_lmse_m,
            z_max_f,
            z_max_m,
            math.log(max(self.max_ew_absu_m, 1e-4) / self.mad_u),
            self.max_ew_tail95 - 0.05,
            self.sr_u2_log,
            sn_cusum_u2,
            sn_max_u2,
            sn_cusum_absu,
            # H3_DYNAMICS_BREAK (18: AR1 + Whiteness + NL-AR3 + 4-Level Haar Wavelet!)
            cum_lmse1,
            uacf1_norm,
            uacf2_norm,
            cum_raw_lvar,
            math.log(max(self.ew_raw_z2_m, 1e-4)),
            math.log1p(self.cusum_u2_pos),
            cum_nl_lmse,
            math.log(max(self.ew_unl2_f, 1e-4)),
            math.log(max(self.ew_unl2_m, 1e-4)),
            cum_nl_lmse - cum_lmse12,
            cum_lhd1,
            cum_lhd2,
            cum_lhd3,
            cum_lhd4,
            math.log(max(self.ew_hd1, 1e-8) / self.hv1),
            math.log(max(self.ew_hd2, 1e-8) / self.hv2),
            math.log(max(self.ew_hd3, 1e-8) / self.hv3),
            math.log(max(self.ew_hd4, 1e-8) / self.hv4),
            # H4_VOL_STRUCTURE_BREAK (11: ARCH5 + Tails + Exact Rolling-20 Local Vol!)
            cum_arch_m,
            cum_arch_v,
            self.ew_arch_m,
            math.log1p(self.cusum_arch_pos),
            cum_tail95,
            cum_tail99,
            self.ew_tail95_m - 0.05,
            cum_lrsd,
            math.log(max(self.ew_rsd_m, 1e-6) / self.rsd_mean_h),
            math.log(max(self.max_rsd, 1e-6) / self.rsd_q90_h),
            math.log(max(r20_sd, 1e-6) / self.rsd_mean_h),
            htw_garch_qfs,
            # H5_SHAPE_DISTORTION & CHAMPION RANK TRANSFORMS (7: zero-outlier Mann-Whitney |u| + Mood!)
            math.log1p(self.cusum_u2_neg),
            self.sum_rua * inv_t - 0.5,
            self.ew_rua_f - 0.5,
            self.ew_rua_m - 0.5,
            (self.sum_ru2 * inv_t - (self.sum_ru * inv_t) ** 2) - 0.0833333,
            math.log1p(self.cs_rua_max),
            self.ew_ru_ext05 - 0.10,
            # CONTEXT (2: NO log1p(t) so trees/MLPs cannot waste capacity on t-prior!)
            self.acf1_h,
            self.kurt_h,
        )
        self.last_feats = feats
        dx_norm = max(-8.0, min(8.0, (x - x1) / self.sd_h))
        sn_inc = max(-6.0, min(8.0, (u2 - 1.0) / max(self.sn_u2, 0.2)))
        self.last_v7_micro = np.array(
            [
                rz,
                abs(rz),
                dx_norm,
                uc,
                absu - self.mad_u,
                u2 - 1.0,
                (logu2 - self.mu_logu2_h) / self.sd_logu2_h,
                unl2 - 1.0,
                arch_err,
                ru - 0.5,
                rua - 0.5,
                sn_inc,
            ],
            dtype=np.float32,
        )
        return feats

    def explain_current_state(self) -> Dict[str, object]:
        """Return explainable ACH breakdown of dominant regime and 5 hypothesis evidence scores."""
        f = self.last_feats
        scores = {
            "H1_LEVEL_BREAK": float(max(0.0, 0.5 * f[0] + 0.8 * f[2] + 0.4 * f[3])),
            "H2_SCALE_TAIL_BREAK": float(max(0.0, 1.5 * max(0.0, f[4]) + 1.0 * max(0.0, f[9]) + 0.4 * max(0.0, f[15]) + 0.25 * max(0.0, f[21]))),
            "H3_DYNAMICS_BREAK": float(max(0.0, 2.0 * f[25] + 0.8 * max(0.0, f[33]) + 0.5 * max(0.0, f[35]))),
            "H4_VOL_STRUCTURE_BREAK": float(max(0.0, 1.0 * max(0.0, f[42]) + 0.8 * f[45] + 0.3 * max(0.0, f[53]))),
            "H5_SHAPE_DISTORTION": float(max(0.0, 0.8 * f[54] + 3.0 * max(0.0, f[55]))),
        }
        top_hyp = max(scores.items(), key=lambda kv: kv[1])[0]
        return {
            "dominant_regime": self.profiler.dominant_regime,
            "regime_probs": {
                REGIME_NAMES[i]: self.profiler.regime_probs[i] for i in range(4)
            },
            "hypothesis_scores": scores,
            "top_hypothesis": top_hyp,
        }
