"""
Pooled multi-stock dataset with strict time splits.

A sample is (stock, bar t). Splits are by the date of t, and a sample only belongs to a split if
its longest outcome (t + 63 trading days) also finishes inside that split, so no label from one
period leaks into the next:

    train:  outcome finished by TRAIN_END
    val:    starts after TRAIN_END, outcome finished by VAL_END   (early stopping + calibration)
    test:   starts after VAL_END                                  (touched once, for the report)

Test samples near today have unknown outcomes for some horizons; those horizons are masked.
Tickers listed in `no_beat` (universe.txt `no-beat`) have every "beats SPY" label masked.

Normal odds (docs/kline_data_plan.md section 13): each row's own rates are blended with the pooled
rate of the served tickers on the same date, pooled from their rolling counts so it too uses only
outcomes known that day. `fit_shrink_weights` picks one weight per rate on validation rows and
`apply_shrink` writes the blend into the scalars the model reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Dict, List, Optional

import numpy as np
import pandas as pd

from kline_model import bootstrap as B
from kline_model import evaluate as E
from kline_model import features as F

TRAIN_END = "2017-12-31"
VAL_END = "2021-12-31"
MAX_H = max(F.HORIZONS.values())


@dataclass
class Pool:
    channels: np.ndarray            # (N, C) all stocks' rows concatenated
    months: np.ndarray              # (N, M) monthly block ending at each row
    scalars: np.ndarray             # (N, S)
    up: np.ndarray                  # (N, H)
    beat: np.ndarray                # (N, H)
    ret_z: np.ndarray               # (N, H)
    logvol: np.ndarray              # (N,)
    dates: np.ndarray               # (N,) datetime64[D]
    end_known: np.ndarray           # (N,) datetime64[D]; 63-day outcome date, NaT when that bar is past the ticker
    ticker_id: np.ndarray           # (N,) int
    tickers: List[str]
    own: np.ndarray                 # (N, 2H) the stock's own normal-odds rates (RATES before blending)
    pooled: np.ndarray              # (N, 2H) pooled rate of the served tickers on the row's date
    pooled_series: pd.DataFrame     # date x RATES, the pooled rates (stored in meta.json for serving)
    splits: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> row indices (window end)

    def windows(self, rows: np.ndarray) -> np.ndarray:
        """(B, LOOKBACK, C) inputs for window-end rows."""
        offs = np.arange(-F.LOOKBACK + 1, 1)
        return self.channels[rows[:, None] + offs[None, :]]

    def month_windows(self, rows: np.ndarray) -> np.ndarray:
        """(B, MONTH_LOOKBACK, M) monthly blocks for window-end rows (valid rows never reach another ticker)."""
        return self.months[rows[:, None] + (F.month_rows(0))[None, :]]


def build_pool(
    frames: Dict[str, pd.DataFrame],
    market: Optional[pd.DataFrame],
    context: Dict[str, pd.Series],
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    no_beat: Collection[str] = (),
    served: Optional[Collection[str]] = None,
) -> Pool:
    """served=None pools every ticker; otherwise only served tickers enter the pooled rates."""
    parts: Dict[str, list] = {k: [] for k in ("ch", "mo", "sc", "up", "bt", "rz", "lv", "dt", "tid")}
    hits: List[pd.DataFrame] = []
    counts: List[pd.DataFrame] = []
    n_up = len(F.HORIZONS)
    valid_parts: List[np.ndarray] = []
    split_rows: Dict[str, list] = {"train": [], "val": [], "test": []}
    tickers: List[str] = []

    for ticker, df in sorted(frames.items()):
        if len(df) < F.MIN_HISTORY + 10:
            print(f"[dataset] skipping {ticker}: only {len(df)} days of history")
            continue
        f = F.build_features(df, market, context)
        lab = F.build_labels(f)
        if served is None or ticker in served:
            h, k = f.base_hits.copy(), f.base_counts.copy()
            if ticker in no_beat:
                h[:, n_up:] = 0.0
                k[:, n_up:] = 0.0
            hits.append(pd.DataFrame(h, index=f.dates))
            counts.append(pd.DataFrame(k, index=f.dates))
        n = len(df)
        dates = f.dates.values.astype("datetime64[D]")
        valid_parts.append(f.valid)

        parts["ch"].append(f.channels)
        parts["mo"].append(f.months)
        parts["sc"].append(f.scalars)
        parts["up"].append(lab.up)
        parts["bt"].append(np.full_like(lab.beat, np.nan) if ticker in no_beat else lab.beat)
        parts["rz"].append(lab.ret_z)
        parts["lv"].append(lab.logvol)
        parts["dt"].append(dates)
        parts["tid"].append(np.full(n, len(tickers), dtype=np.int32))
        tickers.append(ticker)

    if not tickers:
        raise ValueError("no ticker had enough history")
    if not hits:
        raise ValueError("no served ticker to pool normal odds from")
    hit_sum = pd.concat(hits).groupby(level=0).sum()
    count_sum = pd.concat(counts).groupby(level=0).sum()
    pooled_series = pd.DataFrame(F.rate(hit_sum.to_numpy(), count_sum.to_numpy()),
                                 index=hit_sum.index, columns=F.RATES)
    all_dates = np.concatenate(parts["dt"])
    pooled = pooled_series.reindex(pd.DatetimeIndex(all_dates)).to_numpy()
    scalars = np.concatenate(parts["sc"])
    # a row is usable only where both rates exist; a missing pooled rate is never replaced by the own rate
    valid = np.concatenate(valid_parts) & np.isfinite(pooled).all(axis=1)
    t_end = np.datetime64(pd.Timestamp(train_end).date())
    v_end = np.datetime64(pd.Timestamp(val_end).date())
    tid = np.concatenate(parts["tid"])
    # date on which the longest outcome is known: MAX_H rows later in the same ticker (NaT past the end)
    later = np.arange(len(all_dates)) + MAX_H
    same = np.zeros(len(all_dates), dtype=bool)
    inside = later < len(all_dates)
    same[inside] = tid[later[inside]] == tid[inside]
    end_known = np.full(len(all_dates), np.datetime64("NaT", "D"))
    end_known[same] = all_dates[later[same]]
    for name, mask in (("train", valid & (end_known <= t_end)),
                       ("val", valid & (all_dates > t_end) & (end_known <= v_end)),
                       ("test", valid & (all_dates > v_end))):
        split_rows[name] = [np.flatnonzero(mask)]
    pool = Pool(
        channels=np.concatenate(parts["ch"]),
        months=np.concatenate(parts["mo"]),
        scalars=scalars,
        up=np.concatenate(parts["up"]),
        beat=np.concatenate(parts["bt"]),
        ret_z=np.concatenate(parts["rz"]),
        logvol=np.concatenate(parts["lv"]),
        dates=all_dates,
        end_known=end_known,
        ticker_id=tid,
        tickers=tickers,
        own=scalars[:, F.RATE_COLS] + 0.5,
        pooled=pooled,
        pooled_series=pooled_series,
    )
    pool.splits = {k: np.concatenate(v) if v else np.array([], dtype=np.int64) for k, v in split_rows.items()}
    return pool


def served_rows(pool: Pool, rows: np.ndarray, served: Collection[str]) -> np.ndarray:
    """The rows that belong to served tickers (the ones the gates and the screen are scored on)."""
    ids = np.array([i for i, t in enumerate(pool.tickers) if t in served], dtype=pool.ticker_id.dtype)
    return rows[np.isin(pool.ticker_id[rows], ids)]


SHRINK_GRID = np.linspace(0.0, 1.0, 101)


def labels_for_rates(pool: Pool) -> np.ndarray:
    """(N, 2H) outcomes matching RATES: up per horizon, then beat per horizon."""
    return np.concatenate([pool.up, pool.beat], axis=1)


def fit_shrink_weights(pool: Pool, rows: np.ndarray) -> np.ndarray:
    """One weight per rate in [0, 1] minimizing log loss on `rows` (validation). w = 1 is the own rate alone."""
    y_all = labels_for_rates(pool)[rows]
    out = np.ones(len(F.RATES))
    for k in range(len(out)):
        y = y_all[:, k]
        m = ~np.isnan(y)
        if m.sum() < F.MIN_BASE_SAMPLES:
            raise ValueError(f"too few validation outcomes to fit the {F.RATES[k]} weight")
        own, pooled = pool.own[rows][m, k], pool.pooled[rows][m, k]
        losses = [E.log_loss(np.clip(F.shrink(own, pooled, w), B.NORMAL_CLIP, 1 - B.NORMAL_CLIP), y[m]) for w in SHRINK_GRID]
        out[k] = float(SHRINK_GRID[int(np.argmin(losses))])
    return out


def apply_shrink(pool: Pool, weights: np.ndarray) -> None:
    """Write the blended normal odds into the scalars the model reads (centered at 0.5 like the own rates)."""
    # rows without a pooled rate become NaN here; they are never in a split, so no model reads them
    pool.scalars[:, F.RATE_COLS] = (F.shrink(pool.own, pool.pooled, weights) - 0.5).astype(np.float32)


def load_cached_pool(tickers: List[str], train_end: str = TRAIN_END, val_end: str = VAL_END,
                     no_beat: Collection[str] = (), served: Optional[Collection[str]] = None) -> Pool:
    from kline_model.data import MARKET, load_context, load_prices

    frames = {}
    missing = []
    for t in tickers:
        df = load_prices(t)
        if df is None:
            missing.append(t)
        else:
            frames[t] = df
    if missing:
        print(f"[dataset] no cached prices for {len(missing)} tickers (run python -m kline_model.data): {', '.join(missing[:10])}")
    market = load_prices(MARKET)
    context = {k: s for k in F.MODEL_CONTEXT if (s := load_context(k)) is not None}
    absent = [k for k in F.MODEL_CONTEXT if k not in context]
    if market is None or absent:
        raise FileNotFoundError(f"cache missing for {', '.join(absent or [MARKET])}: run python -m kline_model.data")
    return build_pool(frames, market, context, train_end, val_end, no_beat, served)
