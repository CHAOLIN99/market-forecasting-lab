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

Monthly-block channels (one row per trading day e, describing the 21 trading days ending at e; the
model reads the 60 blocks ending at t, t-21, ..., t-21*59, so about 5 years):
    m_ret    log(close[e] / close[e-21]) / (sigma_e * sqrt(21))
    m_range  log(max high / min low over the block) / (sigma_e * sqrt(21))
    m_close  log(close[e] / max high over the block) / (sigma_e * sqrt(21))   (<= 0)
    m_volume log(mean volume over the block / median daily volume of the 252 days before the block)
    m_market log(spy[e] / spy[e-21]) / (SPY sigma_e * sqrt(21))
Blocks end at day t rather than at calendar month ends, so no block is ever half finished and
training and serving cut them identically. SPY is matched by date without filling: if SPY has no
close on a block's first-reference day (e-21) or last day (e), the window is unusable instead of
borrowing another day's price.

Scalars at bar t:
    log annualized sigma; the stock's "normal odds" of being up after each horizon; and its normal
    odds of beating SPY over each horizon. Both rates use the last ~10 years of outcomes already
    known at t. These are the stock's own rates. Training blends each one with the pooled rate of all
    served tickers, `shrink(own, pooled, w)`, before the model sees it, and serving applies the
    same blend with the weights and latest pooled rates stored in meta.json.
    Then the inputs kept by the screen (docs/kline_data_plan.md section 7), exactly as
    `candidate_inputs` defines them: mom_12_1, spy_trend, oil_12m, term_spread.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

FEATURE_VERSION = 4
CHANNELS = ["r", "gap", "upper", "lower", "body", "volume", "market", "vix", "trend50", "trend200"]
MONTH_CHANNELS = ["m_ret", "m_range", "m_close", "m_volume", "m_market"]
HORIZONS: Dict[str, int] = {"1m": 21, "3m": 63}
RATES = [f"normal_{k}" for k in HORIZONS] + [f"beat_normal_{k}" for k in HORIZONS]
SCREENED = ["mom_12_1", "spy_trend", "oil_12m", "term_spread"]
SCALARS = ["log_sigma"] + RATES + SCREENED
RATE_COLS = slice(1, 1 + len(RATES))   # the normal-odds columns of the scalars
MODEL_CONTEXT = ("VIX", "OIL", "DGS10", "DGS3MO")  # context series the model reads
LOOKBACK = 60          # daily candles the model reads
MONTH_DAYS = 21        # trading days per monthly block
MONTH_LOOKBACK = 60    # monthly blocks the model reads (~5 years)
SIGMA_DAYS = 252
WARMUP = 300           # bars of history needed before the first usable daily window
MIN_HISTORY = MONTH_DAYS * (MONTH_LOOKBACK - 1) + WARMUP  # ~6 years before the first usable sample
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
    months: np.ndarray              # (n, len(MONTH_CHANNELS)) float32, block ending at each day
    base_hits: np.ndarray           # (n, 2H) rolling event counts behind RATES (up, then beat)
    base_counts: np.ndarray         # (n, 2H) rolling known-outcome counts behind RATES
    valid: np.ndarray               # (n,) bool: daily and monthly windows ending here are usable
    close: np.ndarray               # (n,)
    market_close: np.ndarray        # (n,) SPY close on the same dates, NaN where SPY has none


def _rolling_sigma(logret: pd.Series) -> pd.Series:
    # std of the 252 returns before day t (shifted so day t's own move is not included)
    return logret.rolling(SIGMA_DAYS, min_periods=SIGMA_DAYS // 2).std().shift(1)


def known_counts(event: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """
    event[s] is the outcome (1/0, NaN if unknown) of the h-day period starting at bar s. Returns, for
    each bar t, (events, periods) among periods finished by t, over the last BASE_WINDOW of them.
    """
    n = len(event)
    known = np.zeros(n)
    hit = np.zeros(n)
    ok = np.isfinite(event[: n - h])
    known[: n - h] = ok
    hit[: n - h] = np.where(ok, event[: n - h], 0.0)
    # outcome of period starting at s is known at bar s + h
    up_known = np.concatenate([np.zeros(h), hit[: n - h]])
    cnt_known = np.concatenate([np.zeros(h), known[: n - h]])
    # rolling window (not expanding) so the value doesn't depend on how far back the data source goes
    cum_up = np.cumsum(up_known)
    cum_n = np.cumsum(cnt_known)
    w = BASE_WINDOW
    cum_up[w:] = cum_up[w:] - cum_up[:-w]
    cum_n[w:] = cum_n[w:] - cum_n[:-w]
    return cum_up, cum_n


def rate(hits: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """hits / counts, NaN until MIN_BASE_SAMPLES outcomes are known."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts >= MIN_BASE_SAMPLES, hits / np.maximum(counts, 1), np.nan)


def known_rate(event: np.ndarray, h: int) -> np.ndarray:
    """Share of events among periods finished by each bar, over the last BASE_WINDOW of them."""
    return rate(*known_counts(event, h))


def shrink(own: np.ndarray, pooled: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Normal odds = w * the stock's own rate + (1 - w) * the pooled rate (docs/kline_data_plan.md section 13)."""
    return w * own + (1.0 - w) * pooled


def up_events(close: np.ndarray, h: int) -> np.ndarray:
    """1 if close[s+h] > close[s], NaN for the last h bars."""
    n = len(close)
    ev = np.full(n, np.nan)
    ev[: n - h] = (close[h:] > close[: n - h]).astype(float)
    return ev


def beat_events(close: np.ndarray, market_close: np.ndarray, h: int) -> np.ndarray:
    """1 if the stock's h-day log return is strictly above SPY's (a tie did not beat), NaN if unknown."""
    n = len(close)
    ev = np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(close[h:] / close[: n - h])
        lm = np.log(market_close[h:] / market_close[: n - h])
    ok = np.isfinite(lr) & np.isfinite(lm)
    ev[: n - h] = np.where(ok, (lr > lm).astype(float), np.nan)
    return ev


def normal_odds_known_at(close: np.ndarray, h: int) -> np.ndarray:
    """Share of past h-day periods that ended higher, counting only periods finished by bar t."""
    return known_rate(up_events(close, h), h)


def beat_odds_known_at(close: np.ndarray, market_close: np.ndarray, h: int) -> np.ndarray:
    """Share of past h-day periods in which the stock beat SPY, counting only periods finished by bar t."""
    return known_rate(beat_events(close, market_close, h), h)


def _monthly(o_h: np.ndarray, o_l: np.ndarray, c: np.ndarray, v: np.ndarray, s: np.ndarray,
             mc: np.ndarray, ms: np.ndarray) -> np.ndarray:
    """(n, len(MONTH_CHANNELS)) block features; NaN where a block can't be computed."""
    d = MONTH_DAYS
    n = len(c)
    scale = s * math.sqrt(d)
    hi = pd.Series(o_h).rolling(d).max().to_numpy()
    lo = pd.Series(o_l).rolling(d).min().to_numpy()
    prev_c = np.concatenate([np.full(d, np.nan), c[: n - d]])
    prev_m = np.concatenate([np.full(d, np.nan), mc[: n - d]])
    vol_mean = pd.Series(v).rolling(d).mean().to_numpy()
    # median daily volume over the 252 days before the block starts (block start = e - d + 1)
    vol_med = pd.Series(v).rolling(SIGMA_DAYS, min_periods=SIGMA_DAYS // 2).median().shift(d).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        m_ret = np.log(c / prev_c) / scale
        m_range = np.log(hi / lo) / scale
        m_close = np.log(c / hi) / scale
        # same convention as the daily volume channel: 0 when volume is missing or zero
        m_vol = np.where((vol_mean > 0) & (vol_med > 0), np.log(vol_mean / vol_med), 0.0)
        m_mkt = np.log(mc / prev_m) / (ms * math.sqrt(d))
    out = np.stack([m_ret, m_range, m_close, m_vol, m_mkt], axis=1)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -CLIP, CLIP)


def month_rows(t: int) -> np.ndarray:
    """Rows of the MONTH_LOOKBACK blocks ending at t, oldest first."""
    return t - MONTH_DAYS * np.arange(MONTH_LOOKBACK - 1, -1, -1)


def build_features(df: pd.DataFrame, market: Optional[pd.DataFrame], context: Dict[str, pd.Series]) -> StockFeatures:
    """
    df:      OHLCV for one stock (adjusted), DatetimeIndex ascending.
    market:  OHLCV for SPY. None leaves no usable window: the monthly market channel and the
             "beats SPY" normal odds need it.
    context: the MODEL_CONTEXT series (FRED levels by date); a day without them is not usable.
    """
    missing = [k for k in MODEL_CONTEXT if k not in context]
    if missing:
        raise ValueError(f"context series missing: {', '.join(missing)}")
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
        mkt_close = market["Close"].reindex(idx).to_numpy(float)
        mkt_sigma = _rolling_sigma(np.log(market["Close"]).diff()).reindex(idx).to_numpy(float)
    else:
        ch_mkt = np.zeros(len(idx))
        mkt_close = np.full(len(idx), np.nan)
        mkt_sigma = np.full(len(idx), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        vix = lagged_on(context["VIX"], idx)
        ch_vix = np.log(vix / 20.0)
    if market is not None and len(market):
        screened = candidate_inputs(df, market, None, context)[SCREENED].to_numpy(float)
    else:
        screened = np.full((len(idx), len(SCREENED)), np.nan)

    channels = np.stack([ch_r, ch_gap, ch_up, ch_lo, ch_body, ch_vol, ch_mkt, ch_vix, ch_t50, ch_t200], axis=1)
    channels = np.clip(np.nan_to_num(channels, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)

    months = _monthly(h, l, c, v, s, mkt_close, mkt_sigma)
    month_ok = np.isfinite(months).all(axis=1)

    counts = [known_counts(up_events(c, hz), hz) for hz in HORIZONS.values()]
    counts += [known_counts(beat_events(c, mkt_close, hz), hz) for hz in HORIZONS.values()]
    base_hits = np.stack([k[0] for k in counts], axis=1)
    base_counts = np.stack([k[1] for k in counts], axis=1)
    scalars = np.column_stack([np.log(s * math.sqrt(TRADING_DAYS)), rate(base_hits, base_counts) - 0.5,
                               np.clip(screened, -CLIP, CLIP)])
    scal_ok = np.isfinite(scalars).all(axis=1) & np.isfinite(ch_vix)

    n = len(idx)
    pos = np.arange(n)
    months_window_ok = np.zeros(n, dtype=bool)
    first = MONTH_DAYS * (MONTH_LOOKBACK - 1)
    if n > first:
        # every one of the 60 blocks ending at t, t-21, ... must be computable
        ok = np.ones(n - first, dtype=bool)
        for k in range(MONTH_LOOKBACK):
            ok &= month_ok[first - MONTH_DAYS * k: n - MONTH_DAYS * k]
        months_window_ok[first:] = ok
    valid = (pos >= MIN_HISTORY) & scal_ok & np.isfinite(sigma) & months_window_ok
    return StockFeatures(
        dates=idx,
        channels=channels.astype(np.float32),
        scalars=np.nan_to_num(scalars).astype(np.float32),
        sigma=np.nan_to_num(sigma, nan=0.0),
        months=np.nan_to_num(months).astype(np.float32),
        base_hits=base_hits,
        base_counts=base_counts,
        valid=valid,
        close=c,
        market_close=mkt_close,
    )


@dataclass
class StockLabels:
    up: np.ndarray        # (n, H) 1.0 / 0.0, NaN when the outcome is not known yet
    beat: np.ndarray      # (n, H) 1.0 if the stock's log return beat SPY's, NaN when unknown
    ret_z: np.ndarray     # (n, H) log return over the horizon / (sigma * sqrt(h)), NaN when unknown
    logvol: np.ndarray    # (n,) log(realized vol over the next 21 days / sigma), NaN when unknown


def build_labels(f: StockFeatures) -> StockLabels:
    c = f.close
    n = len(c)
    up = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    beat = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    ret_z = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, hz in enumerate(HORIZONS.values()):
            lr = np.log(c[hz:] / c[: n - hz])
            up[: n - hz, j] = (lr > 0).astype(np.float32)
            beat[:, j] = beat_events(c, f.market_close, hz)
            ret_z[: n - hz, j] = lr / (f.sigma[: n - hz] * math.sqrt(hz))
        r = np.diff(np.log(c), prepend=np.nan)
        fut = pd.Series(r).rolling(VOL_DAYS).std().shift(-VOL_DAYS).to_numpy()
        logvol = np.log(fut / f.sigma).astype(np.float32)
    ret_z[~np.isfinite(ret_z)] = np.nan
    logvol[~np.isfinite(logvol)] = np.nan
    return StockLabels(up=up, beat=beat, ret_z=ret_z, logvol=logvol)


def window(f: StockFeatures, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model input for bar t: (LOOKBACK, C) daily channels, (MONTH_LOOKBACK, M) monthly blocks, (S,) scalars."""
    return f.channels[t - LOOKBACK + 1: t + 1], f.months[month_rows(t)], f.scalars[t]


# Candidate inputs screened by kline_model.screen (docs/kline_data_plan.md sections 4-5). None is a
# model input until it passes the screen. Each value at bar t uses data known at t's close; context
# series (FRED, Yahoo futures and indexes) use the last value on or before CONTEXT_LAG trading days
# back (default 1), because they are published late or settle at other times of day. FRED's WTI oil
# series runs several days behind (on Saturday 2026-12-05 its last value was Tuesday's), so it waits
# a week; the other FRED series were one trading day behind.
CONTEXT_SERIES = ("VIX", "DGS10", "DGS3MO", "BAA10Y", "OIL", "DOLLAR", "GOLD")
CONTEXT_LAG = {"OIL": 5}
CANDIDATES = ("mom_12_1", "rev_5y_1y", "log_sigma", "spy_trend", "vix", "term_spread", "credit_spread",
              "small_vs_large", "dollar_12m", "oil_12m", "gold_12m")
YEAR = TRADING_DAYS


def lagged_on(series: pd.Series, idx: pd.DatetimeIndex, days: int = 1) -> np.ndarray:
    """Last value of `series` on or before the trading day `days` before each date in idx (NaN before it starts)."""
    s = series[~series.index.duplicated(keep="last")].sort_index()
    return s.reindex(idx.union(s.index)).ffill().reindex(idx).shift(days).to_numpy(float)


def _lagged(x: np.ndarray, days: int) -> np.ndarray:
    """x[t - days], NaN for the first `days` rows."""
    out = np.full(len(x), np.nan)
    if days < len(x):
        out[days:] = x[: len(x) - days]
    return out


def _log_change(x: np.ndarray, days: int) -> np.ndarray:
    """log(x[t] / x[t - days]); NaN where either value is missing or not positive (e.g. oil in April 2020)."""
    prev = _lagged(x, days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(x / prev)
    out[~((x > 0) & (prev > 0))] = np.nan
    return out


def candidate_inputs(df: pd.DataFrame, market: pd.DataFrame, small_caps: Optional[pd.DataFrame],
                     context: Dict[str, pd.Series]) -> pd.DataFrame:
    """
    One row per trading day of df, one column per CANDIDATES name (NaN where it can't be computed):
        mom_12_1        log(close[t-21] / close[t-252]) / (sigma * sqrt(231)): 12-month momentum, skipping the last month
        rev_5y_1y       log(close[t-252] / close[t-1260]) / (sigma * sqrt(1008)): years 5 to 1 back (long-term reversal)
        log_sigma       log annualized sigma (the model already reads it; screened like the rest)
        spy_trend       log(spy[t] / spy[t-252]) / (SPY sigma * sqrt(252))
        vix             log(VIX / 20), previous trading day
        term_spread     DGS10 - DGS3MO in percentage points, previous trading day
        credit_spread   BAA10Y in percentage points, previous trading day
        small_vs_large  12-month log return of IWM minus SPY's
        dollar_12m      12-month log change of the dollar index (DX-Y.NYB), previous trading day
        oil_12m         12-month log change of WTI oil (DCOILWTICO), 5 trading days back
        gold_12m        12-month log change of gold futures (GC=F), previous trading day
    Stock-level returns are scaled by the stock's own sigma like every other input, so they are
    comparable across stocks; market-wide ones are the same for every stock on a day.
    """
    df = df.sort_index()
    idx = df.index
    c = df["Close"].to_numpy(float)
    logc = np.log(c)
    sigma = _rolling_sigma(pd.Series(np.diff(logc, prepend=np.nan), index=idx)).to_numpy()
    s = np.where(sigma > 1e-6, sigma, np.nan)
    mc = market["Close"].reindex(idx).to_numpy(float)
    ms = _rolling_sigma(np.log(market["Close"]).diff()).reindex(idx).to_numpy(float)
    out: Dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        lag21 = _lagged(c, 21)
        out["mom_12_1"] = _log_change(lag21, YEAR - 21) / (s * math.sqrt(YEAR - 21))
        lag_y = _lagged(c, YEAR)
        out["rev_5y_1y"] = _log_change(lag_y, 4 * YEAR) / (s * math.sqrt(4 * YEAR))
        out["log_sigma"] = np.log(s * math.sqrt(TRADING_DAYS))
        out["spy_trend"] = _log_change(mc, YEAR) / (ms * math.sqrt(YEAR))
        ctx = {k: lagged_on(v, idx, CONTEXT_LAG.get(k, 1)) for k, v in context.items()}
        out["vix"] = np.log(ctx["VIX"] / 20.0) if "VIX" in ctx else np.full(len(idx), np.nan)
        out["term_spread"] = ctx["DGS10"] - ctx["DGS3MO"] if {"DGS10", "DGS3MO"} <= set(ctx) else np.full(len(idx), np.nan)
        out["credit_spread"] = ctx.get("BAA10Y", np.full(len(idx), np.nan))
        if small_caps is not None:
            iwm = small_caps["Close"].reindex(idx).to_numpy(float)
            out["small_vs_large"] = _log_change(iwm, YEAR) - _log_change(mc, YEAR)
        else:
            out["small_vs_large"] = np.full(len(idx), np.nan)
        for name, key in (("dollar_12m", "DOLLAR"), ("oil_12m", "OIL"), ("gold_12m", "GOLD")):
            out[name] = _log_change(ctx[key], YEAR) if key in ctx else np.full(len(idx), np.nan)
    frame = pd.DataFrame(out, index=idx)[list(CANDIDATES)]
    return frame.replace([np.inf, -np.inf], np.nan)
