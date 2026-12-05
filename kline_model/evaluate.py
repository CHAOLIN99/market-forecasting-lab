"""
Probability metrics, calibration, baselines and the honesty gate.

The gate decides, per horizon, whether the site may show the model's odds. It passes only if,
on the untouched test period, the calibrated model:
    1. has a lower Brier score than the stock's normal odds,
    2. has a lower log loss than the normal odds,
    3. is well calibrated (expected calibration error <= MAX_ECE), and
    4. beats the normal odds in at least MIN_BOOT_WIN of block-bootstrap resamples. Stocks on the
       same day move together, and overlapping 1-3 month outcomes make neighbouring months
       correlated, so whole runs of months (BLOCK_MONTHS per horizon) are resampled together.
Otherwise the site shows the normal odds and says the model did not earn its place.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

MAX_ECE = 0.03
RANGE_COVERAGE = (0.74, 0.86)  # the 10th-90th percentile band must hold ~80% of outcomes
MIN_BOOT_WIN = 0.975  # with ~5 years of test months, block bootstraps run optimistic; 0.975 keeps
                      # the false-pass rate for a no-skill model near 7% in simulation
BLOCK_MONTHS = {"1w": 1, "1m": 3, "3m": 6}  # >= the outcome horizon, so blocks are ~independent
N_BOOT = 500
SAME_PROB = 1e-6  # closer than this is the same prediction (float32 rounding is ~1e-7)
DISPLAY_BINS = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 1.0001]
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    err = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            err += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return float(err / len(p))


def reliability(p: np.ndarray, y: np.ndarray) -> List[Dict[str, float]]:
    """Bins for the site's "when we said X%, it went up Y% of the time" chart."""
    out = []
    for lo, hi in zip(DISPLAY_BINS[:-1], DISPLAY_BINS[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() == 0:
            continue
        out.append({
            "from": round(lo, 2), "to": round(min(hi, 1.0), 2), "count": int(m.sum()),
            "avg_pred": round(float(p[m].mean()), 4), "actual_up": round(float(y[m].mean()), 4),
        })
    return out


class AdjustmentScale:
    """
    Calibration anchored on the normal odds:  p = sigmoid(prior + a * (z - prior)).

    Only the strength `a` of the model's adjustment is fitted on the validation period. There is no
    free intercept, so calibration cannot absorb the validation years' market mood (e.g. a bull
    run) and carry it into the future. a = 0 means "just use the normal odds".
    """

    def __init__(self, a: float = 1.0) -> None:
        self.a = a

    def fit(self, z: np.ndarray, prior: np.ndarray, y: np.ndarray) -> "AdjustmentScale":
        from scipy.optimize import minimize_scalar

        adj = z - prior
        res = minimize_scalar(lambda a: log_loss(sigmoid(prior + a * adj), y), bounds=(0.0, 3.0), method="bounded")
        self.a = float(res.x)
        return self

    def __call__(self, z: np.ndarray, prior: np.ndarray) -> np.ndarray:
        return sigmoid(prior + self.a * (z - prior))


def fit_range_scale(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, y: np.ndarray, target: float = 0.8) -> float:
    """Factor k so that [mid - k*(mid-lo), mid + k*(hi-mid)] holds `target` of validation outcomes."""
    a, b = 0.2, 5.0
    for _ in range(40):
        k = (a + b) / 2
        cov = np.mean((y >= mid - k * (mid - lo)) & (y <= mid + k * (hi - mid)))
        a, b = (k, b) if cov < target else (a, k)
    return (a + b) / 2


class Platt:
    """p = sigmoid(a * z + b), fitted on the validation period."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a, self.b = a, b

    def fit(self, z: np.ndarray, y: np.ndarray) -> "Platt":
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(z.reshape(-1, 1), y.astype(int))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * z + self.b)


def block_bootstrap(d: np.ndarray, dates: np.ndarray, block_months: int = 1, seed: int = 0) -> Dict[str, float]:
    """
    Circular moving-block bootstrap over calendar months of a per-row loss difference d
    (d > 0 means the model was better). Returns the share of resamples with a positive mean.
    """
    months = dates.astype("datetime64[M]")
    uniq, inv = np.unique(months, return_inverse=True)
    nm = len(uniq)
    sums = np.bincount(inv, weights=d, minlength=nm)
    cnts = np.bincount(inv, minlength=nm).astype(float)
    L = max(1, min(int(block_months), nm))
    n_blocks = -(-nm // L)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, nm, size=(N_BOOT, n_blocks))
    idx = ((starts[:, :, None] + np.arange(L)) % nm).reshape(N_BOOT, -1)[:, :nm]
    improvement = sums[idx].sum(1) / cnts[idx].sum(1)
    return {
        "improvement": float(d.mean()),
        "ci_low": float(np.quantile(improvement, 0.05)),
        "ci_high": float(np.quantile(improvement, 0.95)),
        "win_share": float(np.mean(improvement > 0)),
        "months": int(nm),
        "block_months": int(L),
    }


def month_block_bootstrap(p_model: np.ndarray, p_base: np.ndarray, y: np.ndarray, dates: np.ndarray,
                          block_months: int = 1, seed: int = 0) -> Dict[str, float]:
    """
    Block bootstrap of the Brier improvement of p_model over p_base. Rows where the two predictions
    agree to float precision count as a tie (exactly 0), so a model that just repeats the normal odds
    can't "win" resamples on rounding noise.
    """
    d = (p_base - y) ** 2 - (p_model - y) ** 2
    d[np.abs(p_model - p_base) <= SAME_PROB] = 0.0
    out = block_bootstrap(d, dates, block_months, seed)
    out["brier_improvement"] = out.pop("improvement")
    return out


def summarize(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    out = {"brier": brier(p, y), "log_loss": log_loss(p, y), "ece": ece(p, y),
           "accuracy": float(np.mean((p > 0.5) == (y == 1))), "mean_pred": float(p.mean()),
           "actual_up": float(y.mean()), "n": int(len(y))}
    try:
        out["auc"] = float(roc_auc_score(y, p))
    except ValueError:
        out["auc"] = float("nan")
    return out


def gate(model: Dict[str, float], normal: Dict[str, float], boot: Dict[str, float]) -> Dict[str, object]:
    checks = {
        "beats_normal_brier": model["brier"] < normal["brier"],
        "beats_normal_log_loss": model["log_loss"] < normal["log_loss"],
        "calibrated": model["ece"] <= MAX_ECE,
        "robust_across_months": boot["win_share"] >= MIN_BOOT_WIN,
    }
    return {"passed": all(checks.values()), "checks": checks}


def summary_features(windows: np.ndarray, scalars: np.ndarray) -> np.ndarray:
    """Hand-made features for the logistic-regression baseline (same information as the model)."""
    r = windows[:, :, 0]
    return np.column_stack([
        scalars,
        r[:, -5:].sum(1), r[:, -21:].sum(1), r.sum(1),
        r[:, -21:].std(1),
        windows[:, -1, 5:],        # last day's volume, market, vix, trends
        windows[:, -5:, 4].mean(1),  # recent body
    ])
