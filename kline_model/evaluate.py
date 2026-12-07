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

from typing import Dict, List, Sequence

import numpy as np

from kline_model.bootstrap import MIN_BOOT_WIN

MAX_ECE = 0.03
RANGE_COVERAGE = (0.74, 0.86)  # the 10th-90th percentile band must hold ~80% of outcomes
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


def fit_range_bands(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, y: np.ndarray, log_sigma: np.ndarray,
                    groups: int = 5, tail: float = 0.10) -> Dict[str, List[float]]:
    """Per volatility group and per side, the scale that puts `tail` of these outcomes outside.

    One scale for every stock leaves low-volatility names (index ETFs) too narrow and high-volatility
    names too wide. Edges are the group quantiles of log_sigma; within a group the lower scale is the
    (1 - tail) quantile of (mid - y) / (mid - lo), and the upper scale the same for (y - mid) / (hi - mid).
    """
    edges = np.quantile(log_sigma, np.arange(1, groups) / groups)
    group = np.searchsorted(edges, log_sigma)
    lower, upper = [], []
    for g in range(groups):
        m = group == g
        lower.append(float(np.quantile((mid[m] - y[m]) / (mid[m] - lo[m]), 1 - tail)))
        upper.append(float(np.quantile((y[m] - mid[m]) / (hi[m] - mid[m]), 1 - tail)))
    return {"sigma_edges": [float(v) for v in edges], "lower": lower, "upper": upper}


def apply_range_bands(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, log_sigma: np.ndarray,
                      bands: Dict[str, Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """[mid - lower*(mid-lo), mid + upper*(hi-mid)] for the volatility group of each log_sigma.

    Numpy only: serving imports this without the training stack. `log_sigma` may be one value.
    """
    edges = np.asarray(bands["sigma_edges"], dtype=float)
    lower = np.asarray(bands["lower"], dtype=float)
    upper = np.asarray(bands["upper"], dtype=float)
    group = np.searchsorted(edges, np.asarray(log_sigma, dtype=float))
    lo_a = np.asarray(lo, dtype=float)
    mid_a = np.asarray(mid, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    return mid_a - lower[group] * (mid_a - lo_a), mid_a + upper[group] * (hi_a - mid_a)


def walk_forward_range(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, y: np.ndarray, log_sigma: np.ndarray,
                       sample_dates: np.ndarray, end_known: np.ndarray, fit_from: np.datetime64,
                       first_year: int) -> Dict[str, object]:
    """Refit the range each January on outcomes already known, and score that calendar year.

    A fit row is dated on or after `fit_from` (the day after train end, matching validation's
    `all_dates > t_end`) — earlier rows are the training period, whose quantiles the network already
    fit — and its 63-day outcome (`end_known`) falls strictly before the cutoff. Both horizons use
    that date: it is later than a 1-month outcome, so the 1-month fit stays conservative.
    Year Y is scored on rows dated in Y whose return is known. The served widths use every such fit row.
    """
    lo, mid, hi, y = (np.asarray(a, dtype=float) for a in (lo, mid, hi, y))
    log_sigma = np.asarray(log_sigma, dtype=float)
    sample_dates = np.asarray(sample_dates, dtype="datetime64[D]")
    end_known = np.asarray(end_known, dtype="datetime64[D]")
    fit_from = np.datetime64(fit_from, "D")
    known = np.isfinite(y) & np.isfinite(lo) & np.isfinite(mid) & np.isfinite(hi) & np.isfinite(log_sigma)
    eligible = known & (sample_dates >= fit_from) & ~np.isnat(end_known)
    if not eligible.any():
        raise ValueError(f"no row dated on or after {fit_from} has a known 63-day outcome")

    def scored(mask: np.ndarray, bands: Dict[str, List[float]]) -> tuple[float, List[object], np.ndarray]:
        lo_b, hi_b = apply_range_bands(lo[mask], mid[mask], hi[mask], log_sigma[mask], bands)
        hit = (y[mask] >= lo_b) & (y[mask] <= hi_b)
        group = np.searchsorted(np.asarray(bands["sigma_edges"], dtype=float), log_sigma[mask])
        groups: List[object] = []
        for g in range(len(bands["lower"])):
            sel = group == g
            groups.append(float(hit[sel].mean()) if sel.any() else None)
        return float(hit.mean()), groups, hit

    last_year = int(sample_dates[known].astype("datetime64[Y]").astype(int).max() + 1970) if known.any() else first_year - 1
    years: Dict[int, Dict[str, object]] = {}
    hits: List[np.ndarray] = []
    for year in range(int(first_year), last_year + 1):
        cutoff = np.datetime64(f"{year}-01-01")
        fit_m = eligible & (end_known < cutoff)
        score_m = known & (sample_dates >= cutoff) & (sample_dates < np.datetime64(f"{year + 1}-01-01"))
        if not score_m.any():
            continue
        if not fit_m.any():
            raise ValueError(f"no outcomes known before {year} to fit the range")
        bands = fit_range_bands(lo[fit_m], mid[fit_m], hi[fit_m], y[fit_m], log_sigma[fit_m])
        coverage, groups, hit = scored(score_m, bands)
        years[year] = {"coverage": coverage, "groups": groups, "bands": bands, "n": int(score_m.sum())}
        hits.append(hit)
    final = fit_range_bands(lo[eligible], mid[eligible], hi[eligible], y[eligible], log_sigma[eligible])
    return {
        "years": years,
        "coverage": float(np.concatenate(hits).mean()) if hits else float("nan"),
        "bands": final,
        "outcomes_known_by": str(end_known[eligible].max()),
    }


class Platt:
    """p = sigmoid(a * z + b), fitted on the validation period."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a, self.b = a, b

    def fit(self, z: np.ndarray, y: np.ndarray) -> "Platt":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(z.reshape(-1, 1), y.astype(int))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * z + self.b)


def summarize(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    out = {"brier": brier(p, y), "log_loss": log_loss(p, y), "ece": ece(p, y),
           "accuracy": float(np.mean((p > 0.5) == (y == 1))), "mean_pred": float(p.mean()),
           "actual_up": float(y.mean()), "n": int(len(y))}
    try:
        from sklearn.metrics import roc_auc_score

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
