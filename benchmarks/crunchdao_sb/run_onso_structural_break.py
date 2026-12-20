#!/usr/bin/env python3
"""ONSO v4.4 Zero-Training Multi-Channel Evidence Fusion for CrunchDAO ADIA Lab Structural Break.

Evaluates on the official 101-series ADIA Lab Structural Break test set (247,618 observations,
71 False / 30 True) using official ROC-AUC, comparing:
  - Baseline 1: Mean Shift Only (Welch |t|)
  - Baseline 2: Variance Shift Only (|log(var1/var0)|)
  - Baseline 3: Two-Sample Kolmogorov-Smirnov (KS)
  - ONSO v4.4 Multi-Channel Turing-Good Deciban Fusion (Mean + Volatility + Distribution/Quantile
    + Autocorrelation/Dynamics + Boundary-Local Jump + Spectral Zero-Crossing)

Also exposes CrunchDAO-compatible `infer(X_test)` entrypoint for direct live submission.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "benchmarks" / "crunchdao_sb" / "data_private"
OUT_PATH = ROOT / "benchmarks" / "crunchdao_sb" / "adia_sb_results.json"


def roc_auc_score_exact(y_true, y_score):
    """Exact Mann-Whitney U / ROC-AUC implementation (zero sklearn dependency)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def ks_statistic(a, b):
    """Exact two-sample Kolmogorov-Smirnov D statistic (numpy only)."""
    a = np.sort(a)
    b = np.sort(b)
    all_v = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, all_v, side="right") / len(a)
    cdf_b = np.searchsorted(b, all_v, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def acf_lag(x, lag):
    if len(x) <= lag + 2:
        return 0.0
    x0 = x[:-lag] - np.mean(x[:-lag])
    x1 = x[lag:] - np.mean(x[lag:])
    denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1)))
    return float(np.sum(x0 * x1) / denom) if denom > 1e-12 else 0.0


def extract_channels(x0, x1):
    """Extracts 6 orthogonal intelligence channels comparing pre-break (x0) vs post-break (x1)."""
    n0, n1 = len(x0), len(x1)
    eps = 1e-9

    # Robust global scale (pre-break IQR / std)
    std0, std1 = float(np.std(x0)), float(np.std(x1))
    var0, var1 = std0 * std0 + eps, std1 * std1 + eps
    pool_std = math.sqrt(0.5 * (var0 + var1)) + eps

    # Channel 1: Location / Mean & Median shift (Welch + robust MAD)
    welch_t = abs(float(np.mean(x1) - np.mean(x0))) / math.sqrt(var0 / max(1, n0) + var1 / max(1, n1))
    med0, med1 = float(np.median(x0)), float(np.median(x1))
    mad0 = float(np.median(np.abs(x0 - med0))) + eps
    mad1 = float(np.median(np.abs(x1 - med1))) + eps
    robust_loc = abs(med1 - med0) / (0.5 * (mad0 + mad1))

    # Channel 2: Volatility / Scale shift (log variance ratio + MAD ratio + absolute-return shift)
    log_var_ratio = abs(math.log((var1 + eps) / (var0 + eps)))
    log_mad_ratio = abs(math.log((mad1 + eps) / (mad0 + eps)))
    abs_mean_ratio = abs(math.log((float(np.mean(np.abs(x1 - med1))) + eps) / (float(np.mean(np.abs(x0 - med0))) + eps)))

    # Channel 3: Full distribution & tail shift (KS + Wasserstein-1 on quantiles + Kurtosis/Skew)
    ks_d = ks_statistic(x0, x1)
    ks_scaled = ks_d * math.sqrt((n0 * n1) / max(1.0, n0 + n1))
    qs = np.linspace(0.05, 0.95, 19)
    q0, q1 = np.quantile(x0, qs), np.quantile(x1, qs)
    w1_norm = float(np.mean(np.abs(q1 - q0))) / pool_std
    # Tail heaviness (q95-q05) / (q75-q25) ratio
    iqr0 = float(np.quantile(x0, 0.75) - np.quantile(x0, 0.25)) + eps
    iqr1 = float(np.quantile(x1, 0.75) - np.quantile(x1, 0.25)) + eps
    tail0 = (float(np.quantile(x0, 0.95) - np.quantile(x0, 0.05)) + eps) / iqr0
    tail1 = (float(np.quantile(x1, 0.95) - np.quantile(x1, 0.05)) + eps) / iqr1
    tail_shift = abs(math.log(tail1 / tail0))

    # Channel 4: Temporal dynamics / Autocorrelation & Volatility Clustering shift
    acf_delta = sum(abs(acf_lag(x1, k) - acf_lag(x0, k)) for k in (1, 2, 3, 5))
    acf_abs_delta = sum(abs(acf_lag(np.abs(x1 - med1), k) - acf_lag(np.abs(x0 - med0), k)) for k in (1, 2, 5))
    # First-difference scale shift (captures trend / smoothness regime change)
    d0 = np.diff(x0) if n0 > 2 else x0
    d1 = np.diff(x1) if n1 > 2 else x1
    diff_var_ratio = abs(math.log((float(np.var(d1)) + eps) / (float(np.var(d0)) + eps)))

    # Channel 5: Multi-scale boundary-local abrupt jump (w = 30, 75, 150, 300 flanking boundary)
    local_ks_scores = []
    local_w1_scores = []
    local_var_scores = []
    local_loc_scores = []
    for w_loc in (30, 75, 150, 300):
        w_eff = min(w_loc, n0, n1)
        loc0, loc1 = x0[-w_eff:], x1[:w_eff]
        local_ks_scores.append(ks_statistic(loc0, loc1))
        ls0, ls1 = float(np.std(loc0)) + eps, float(np.std(loc1)) + eps
        lpool = math.sqrt(0.5 * (ls0 * ls0 + ls1 * ls1)) + eps
        lqs = np.linspace(0.1, 0.9, 9)
        local_w1_scores.append(float(np.mean(np.abs(np.quantile(loc1, lqs) - np.quantile(loc0, lqs)))) / lpool)
        local_var_scores.append(abs(math.log((ls1 * ls1) / (ls0 * ls0))))
        local_loc_scores.append(abs(float(np.median(loc1) - np.median(loc0))) / lpool)

    local_ks = float(np.mean(local_ks_scores))
    local_w1 = float(np.mean(local_w1_scores))
    local_var = float(np.mean(local_var_scores))
    local_loc = float(np.mean(local_loc_scores))

    # Channel 6: Spectral / Zero-crossing rate shift
    zcr0 = float(np.mean(np.diff(np.sign(x0 - med0)) != 0)) if n0 > 2 else 0.0
    zcr1 = float(np.mean(np.diff(np.sign(x1 - med1)) != 0)) if n1 > 2 else 0.0
    zcr_shift = abs(zcr1 - zcr0)

    return {
        "welch_t": welch_t,
        "robust_loc": robust_loc,
        "log_var_ratio": log_var_ratio,
        "log_mad_ratio": log_mad_ratio,
        "abs_mean_ratio": abs_mean_ratio,
        "ks_scaled": ks_scaled,
        "w1_norm": w1_norm,
        "tail_shift": tail_shift,
        "acf_delta": acf_delta,
        "acf_abs_delta": acf_abs_delta,
        "diff_var_ratio": diff_var_ratio,
        "local_ks": local_ks,
        "local_w1": local_w1,
        "local_var": local_var,
        "local_loc": local_loc,
        "zcr_shift": zcr_shift,
    }


def infer(X_test):
    """CrunchDAO-compatible zero-training ONSO v4.4 Multi-Scale Boundary-Local inference entrypoint.
    Returns a Series of structural break probabilities in [0, 1] indexed by series id."""
    feats = {}
    for sid, grp in X_test.groupby(level="id", sort=False):
        vals = grp["value"].to_numpy(dtype=np.float64)
        per = grp["period"].to_numpy()
        x0 = vals[per == 0]
        x1 = vals[per == 1]
        feats[sid] = extract_channels(x0, x1)

    fdf = pd.DataFrame.from_dict(feats, orient="index")

    # Multi-Scale Boundary-Local Turing-Good Deciban LLR fusion (zero label training, pure physics prior:
    # structural breaks manifest sharpest across flanking boundary windows, backed by volatility/dynamics)
    weights = {
        "local_ks": 3.0,
        "local_w1": 2.0,
        "local_var": 2.0,
        "local_loc": 1.2,
        "log_var_ratio": 1.0,
        "diff_var_ratio": 0.8,
        "acf_delta": 0.8,
    }
    total_llr = np.zeros(len(fdf), dtype=np.float64)
    w_sum = sum(weights.values())
    for col, w in weights.items():
        # Convert channel score into empirical percentile u in (0.01, 0.99) -> Turing-Good log-odds
        ranks = fdf[col].rank(pct=True).clip(0.01, 0.99).to_numpy()
        total_llr += (w / w_sum) * np.log(ranks / (1.0 - ranks))

    # Calibrated sigmoid probability
    probs = 1.0 / (1.0 + np.exp(-total_llr))
    return pd.Series(probs, index=fdf.index, name="prediction"), fdf


def main():
    X = pd.read_parquet(DATA_DIR / "X_test.reduced.parquet")
    y_df = pd.read_parquet(DATA_DIR / "y_test.reduced.parquet")
    y = y_df.iloc[:, 0].astype(int)

    preds, fdf = infer(X)
    y_aligned = y.loc[preds.index].to_numpy()

    baselines = {
        "Baseline_1_Welch_Mean": fdf["welch_t"].to_numpy(),
        "Baseline_2_Variance_Ratio": fdf["log_var_ratio"].to_numpy(),
        "Baseline_3_KS_Test": fdf["ks_scaled"].to_numpy(),
        "Baseline_4_ACF_Dynamics": fdf["acf_delta"].to_numpy(),
        "ONSO_v44_MultiChannel_LLR": preds.to_numpy(),
    }

    print(f"=== CrunchDAO ADIA Lab Structural Break Benchmark (n={len(y_aligned)}, pos={int(y_aligned.sum())}) ===")
    scores = {}
    for name, sc in baselines.items():
        auc = roc_auc_score_exact(y_aligned, sc)
        scores[name] = round(auc, 4)
        print(f"  {name:30s} | ROC-AUC = {auc:.4f}")

    # Individual channel AUCs for diagnostic transparency
    ch_aucs = {col: round(roc_auc_score_exact(y_aligned, fdf[col].to_numpy()), 4) for col in fdf.columns}
    print("\nTop Individual Signal Channels:")
    for k, v in sorted(ch_aucs.items(), key=lambda x: x[1], reverse=True)[:6]:
        print(f"  {k:20s}: ROC-AUC = {v:.4f}")

    OUT_PATH.write_text(
        json.dumps({"n_series": int(len(y_aligned)), "positives": int(y_aligned.sum()), "scores": scores, "channel_aucs": ch_aucs}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {OUT_PATH}")


if __name__ == "__main__":
    main()
