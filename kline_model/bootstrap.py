"""
Month-block bootstrap and gate constants shared by the honesty gate (kline_model/evaluate.py),
inference and the similar-charts track record (api/analysis.py). Numpy only, so the web server
can use it without the training dependencies.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

MIN_BOOT_WIN = 0.975  # with ~5 years of test months, block bootstraps run optimistic; 0.975 keeps
                      # the false-pass rate for a no-skill model near 7% in simulation
BLOCK_MONTHS = {"1m": 3, "3m": 6}  # >= the outcome horizon, so blocks are ~independent
N_BOOT = 500
# Normal odds are kept inside [NORMAL_CLIP, 1 - NORMAL_CLIP] wherever they are a prior or a baseline,
# so the model and the normal odds it is scored against use the same value.
NORMAL_CLIP = 0.02
SAME_PROB = 1e-6  # closer than this is the same prediction (float32 rounding is ~1e-7)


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
