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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Dict, List, Optional

import numpy as np
import pandas as pd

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
    ticker_id: np.ndarray           # (N,) int
    tickers: List[str]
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
    vix: Optional[pd.Series],
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
    no_beat: Collection[str] = (),
) -> Pool:
    parts: Dict[str, list] = {k: [] for k in ("ch", "mo", "sc", "up", "bt", "rz", "lv", "dt", "tid")}
    split_rows: Dict[str, list] = {"train": [], "val": [], "test": []}
    tickers: List[str] = []
    offset = 0
    t_end = np.datetime64(pd.Timestamp(train_end).date())
    v_end = np.datetime64(pd.Timestamp(val_end).date())

    for ticker, df in sorted(frames.items()):
        if len(df) < F.MIN_HISTORY + 10:
            print(f"[dataset] skipping {ticker}: only {len(df)} days of history")
            continue
        f = F.build_features(df, market, vix)
        lab = F.build_labels(f)
        n = len(df)
        dates = f.dates.values.astype("datetime64[D]")
        # date on which the longest outcome is known (NaT past the end of data)
        end_known = np.full(n, np.datetime64("NaT"), dtype="datetime64[D]")
        end_known[: n - MAX_H] = dates[MAX_H:]

        valid = f.valid
        local = np.arange(n)
        tr = valid & (end_known <= t_end)
        va = valid & (dates > t_end) & (end_known <= v_end)
        te = valid & (dates > v_end)
        split_rows["train"].append(local[tr] + offset)
        split_rows["val"].append(local[va] + offset)
        split_rows["test"].append(local[te] + offset)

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
        offset += n

    if not tickers:
        raise ValueError("no ticker had enough history")
    pool = Pool(
        channels=np.concatenate(parts["ch"]),
        months=np.concatenate(parts["mo"]),
        scalars=np.concatenate(parts["sc"]),
        up=np.concatenate(parts["up"]),
        beat=np.concatenate(parts["bt"]),
        ret_z=np.concatenate(parts["rz"]),
        logvol=np.concatenate(parts["lv"]),
        dates=np.concatenate(parts["dt"]),
        ticker_id=np.concatenate(parts["tid"]),
        tickers=tickers,
    )
    pool.splits = {k: np.concatenate(v) if v else np.array([], dtype=np.int64) for k, v in split_rows.items()}
    return pool


def load_cached_pool(tickers: List[str], train_end: str = TRAIN_END, val_end: str = VAL_END,
                     no_beat: Collection[str] = ()) -> Pool:
    from kline_model.data import MARKET, load_prices, load_vix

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
    vix = load_vix()
    if market is None or vix is None:
        raise FileNotFoundError("SPY or VIX cache missing: run python -m kline_model.data")
    return build_pool(frames, market, vix, train_end, val_end, no_beat)
