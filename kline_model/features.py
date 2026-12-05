"""
Model inputs and labels, shared by training (kline_model.dataset) and serving (kline_model.inference).

Only numpy/pandas here, so the API can import it without torch. Every value at bar t uses data
up to and including bar t's close: features are causal by construction.

Per-day channels (one row per trading day), all scale-free so one model works for every stock:
    r        close-to-close log return / sigma
    gap      open vs previous close / sigma
    upper    upper wick:  log(high / max(open, close)) / sigma
    lower    lower wick:  log(min(open, close) / low) / sigma
    body     log(close / open) / sigma
    volume   log(volume / median volume of the previous 50 days)
    market   S&P 500 (SPY) log return / SPY sigma
    vix      log(VIX / 20), using the previous trading day's VIX close (FRED publishes with a lag,
             so the same-day value is often missing when serving; lagging it keeps training and
             serving identical)
    trend50  log(close / 50-day average), scaled by sigma * sqrt(50)
    trend200 log(close / 200-day average), scaled by sigma * sqrt(200)

sigma is the stock's daily return standard deviation over the 252 days *before* that day.

Scalars at bar t:
    log annualized sigma, and the stock's "normal odds" of being up after each horizon over the
    last ~10 years, using only outcomes already known at t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

FEATURE_VERSION = 2
CHANNELS = ["r", "gap", "upper", "lower", "body", "volume", "market", "vix", "trend50", "trend200"]
SCALARS = ["log_sigma", "normal_1w", "normal_1m", "normal_3m"]
HORIZONS: Dict[str, int] = {"1w": 5, "1m": 21, "3m": 63}
LOOKBACK = 60          # candles the model reads
SIGMA_DAYS = 252
WARMUP = 300           # bars of history needed before the first usable sample
MIN_BASE_SAMPLES = 120 # outcomes needed before the normal odds are trusted
BASE_WINDOW = 2520     # normal odds use the last ~10 years of outcomes
VOL_DAYS = 21          # horizon of the volatility target
CLIP = 8.0
TRADING_DAYS = 252


@dataclass
class StockFeatures:
    dates: pd.DatetimeIndex
    channels: np.ndarray            # (n, len(CHANNELS)) float32
    scalars: np.ndarray             # (n, len(SCALARS)) float32
    sigma: np.ndarray               # (n,) daily sigma used for scaling
    valid: np.ndarray               # (n,) bool: a LOOKBACK window ending here is usable
    close: np.ndarray               # (n,)


def _rolling_sigma(logret: pd.Series) -> pd.Series:
    # std of the 252 returns before day t (shifted so day t's own move is not included)
    return logret.rolling(SIGMA_DAYS, min_periods=SIGMA_DAYS // 2).std().shift(1)


def normal_odds_known_at(close: np.ndarray, h: int) -> np.ndarray:
    """Share of past h-day periods that ended higher, counting only periods finished by bar t."""
    n = len(close)
    up = np.zeros(n)
    up[: n - h] = (close[h:] > close[: n - h]).astype(float)
    known = np.zeros(n)
    known[: n - h] = 1.0
    # outcome of period starting at s is known at bar s + h
    up_known = np.concatenate([np.zeros(h), up[: n - h]])
    cnt_known = np.concatenate([np.zeros(h), known[: n - h]])
    # rolling window (not expanding) so the value doesn't depend on how far back the data source goes
    cum_up = np.cumsum(up_known)
    cum_n = np.cumsum(cnt_known)
    w = BASE_WINDOW
    cum_up[w:] = cum_up[w:] - cum_up[:-w]
    cum_n[w:] = cum_n[w:] - cum_n[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cum_n >= MIN_BASE_SAMPLES, cum_up / np.maximum(cum_n, 1), np.nan)
    return out


def build_features(df: pd.DataFrame, market: Optional[pd.DataFrame], vix: Optional[pd.Series]) -> StockFeatures:
    """
    df:     OHLCV for one stock (adjusted), DatetimeIndex ascending.
    market: OHLCV for SPY (or None -> market channel is 0).
    vix:    daily VIX level series (or None -> vix channel is 0).
    """
    df = df.sort_index()
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    v = df["Volume"].to_numpy(float)
    idx = df.index
    logc = np.log(c)
    r = pd.Series(np.diff(logc, prepend=np.nan), index=idx)
    sigma = _rolling_sigma(r).to_numpy()
    s = np.where(sigma > 1e-6, sigma, np.nan)

    prev_c = np.concatenate([[np.nan], c[:-1]])
    top = np.maximum(o, c)
    bot = np.minimum(o, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        ch_r = r.to_numpy() / s
        ch_gap = np.log(o / prev_c) / s
        ch_up = np.log(h / top) / s
        ch_lo = np.log(bot / l) / s
        ch_body = np.log(c / o) / s
        med_v = pd.Series(v, index=idx).rolling(50, min_periods=20).median().shift(1).to_numpy()
        ch_vol = np.where((v > 0) & (med_v > 0), np.log(v / med_v), 0.0)
        sma50 = pd.Series(c).rolling(50).mean().to_numpy()
        sma200 = pd.Series(c).rolling(200).mean().to_numpy()
        ch_t50 = np.log(c / sma50) / (s * math.sqrt(50))
        ch_t200 = np.log(c / sma200) / (s * math.sqrt(200))

    if market is not None and len(market):
        mc = market["Close"].reindex(idx).ffill()
        mr = np.log(mc).diff()
        ms = _rolling_sigma(np.log(market["Close"]).diff()).reindex(idx).ffill()
        ch_mkt = (mr / ms).to_numpy()
    else:
        ch_mkt = np.zeros(len(idx))
    if vix is not None and len(vix):
        vv = vix.reindex(idx.union(vix.index)).sort_index().ffill().reindex(idx).shift(1)
        ch_vix = np.log(vv.to_numpy() / 20.0)
    else:
        ch_vix = np.zeros(len(idx))

    channels = np.stack([ch_r, ch_gap, ch_up, ch_lo, ch_body, ch_vol, ch_mkt, ch_vix, ch_t50, ch_t200], axis=1)
    channels = np.clip(np.nan_to_num(channels, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)

    scal = [np.log(s * math.sqrt(TRADING_DAYS))]
    for hz in HORIZONS.values():
        scal.append(normal_odds_known_at(c, hz) - 0.5)
    scalars = np.stack(scal, axis=1)
    scal_ok = np.isfinite(scalars).all(axis=1)

    pos = np.arange(len(idx))
    valid = (pos >= max(WARMUP, LOOKBACK)) & scal_ok & np.isfinite(sigma)
    return StockFeatures(
        dates=idx,
        channels=channels.astype(np.float32),
        scalars=np.nan_to_num(scalars).astype(np.float32),
        sigma=np.nan_to_num(sigma, nan=0.0),
        valid=valid,
        close=c,
    )


@dataclass
class StockLabels:
    up: np.ndarray        # (n, H) 1.0 / 0.0, NaN when the outcome is not known yet
    ret_z: np.ndarray     # (n, H) log return over the horizon / (sigma * sqrt(h)), NaN when unknown
    logvol: np.ndarray    # (n,) log(realized vol over the next 21 days / sigma), NaN when unknown


def build_labels(f: StockFeatures) -> StockLabels:
    c = f.close
    n = len(c)
    up = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    ret_z = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, hz in enumerate(HORIZONS.values()):
            lr = np.log(c[hz:] / c[: n - hz])
            up[: n - hz, j] = (lr > 0).astype(np.float32)
            ret_z[: n - hz, j] = lr / (f.sigma[: n - hz] * math.sqrt(hz))
        r = np.diff(np.log(c), prepend=np.nan)
        fut = pd.Series(r).rolling(VOL_DAYS).std().shift(-VOL_DAYS).to_numpy()
        logvol = np.log(fut / f.sigma).astype(np.float32)
    ret_z[~np.isfinite(ret_z)] = np.nan
    logvol[~np.isfinite(logvol)] = np.nan
    return StockLabels(up=up, ret_z=ret_z, logvol=logvol)


def window(f: StockFeatures, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Model input for bar t: (LOOKBACK, C) channels and (S,) scalars."""
    return f.channels[t - LOOKBACK + 1: t + 1], f.scalars[t]
