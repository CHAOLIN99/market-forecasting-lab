"""
K-line analysis for one stock, written for people new to investing.

Everything here is computed from daily OHLCV bars only:

- indicators for the chart (moving averages, Bollinger bands, RSI, MACD)
- candlestick patterns, each with how often it was actually followed by a rise
  on this stock (most patterns turn out to be close to a coin flip)
- "normal odds": how often the stock rose over 1 month / 3 months
- "similar charts": the past moments whose last 40 days looked most like today,
  and what happened next (the analog method)
- a walk-forward track record that checks whether the analog odds beat the
  normal odds on past dates, using only data available at each date
- plain-language readings and risk numbers

The analog odds are the slot the deep-learning model will fill later: it will
replace the hand-built window features with a learned chart embedding trained
across many stocks, and its odds go through the same track-record check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from kline_model.data import MARKET as BENCHMARK
from kline_model.bootstrap import BLOCK_MONTHS, MIN_BOOT_WIN, month_block_bootstrap
from kline_model.features import HORIZONS, TRADING_DAYS

HORIZON_LABELS = {"1m": "1 month", "3m": "3 months"}
WINDOW = 40            # days of chart compared in the similar-chart search
VOL_LOOKBACK = 252     # days used to scale a window by the stock's own volatility
N_NEIGHBORS = 50       # similar past charts used for the odds
MIN_NEIGHBORS = 15     # below this the odds are not shown
MIN_GAP = 10           # min trading days between two chosen similar charts
SHRINK = 10            # pseudo-count pulling analog odds toward the normal odds
CANDLE_WEIGHT = 0.5    # weight of the last-5-candle block vs. the price path


def _f(x: Any, nd: int = 6) -> Optional[float]:
    """JSON-safe float (NaN/inf -> None)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _series(s: pd.Series, nd: int = 4) -> List[Optional[float]]:
    return [_f(v, nd) for v in s.to_numpy()]


# --------------------------------------------------------------------------- #
# Indicators
# --------------------------------------------------------------------------- #

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(down != 0, 100.0)


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    out = pd.DataFrame(index=df.index)
    for n in (20, 50, 200):
        out[f"sma{n}"] = c.rolling(n).mean()
    std20 = c.rolling(20).std()
    out["bb_upper"] = out["sma20"] + 2 * std20
    out["bb_lower"] = out["sma20"] - 2 * std20
    out["rsi14"] = rsi(c)
    out["vol_avg20"] = df["Volume"].rolling(20).mean()
    return out


# --------------------------------------------------------------------------- #
# Candlestick patterns
# --------------------------------------------------------------------------- #

PATTERN_INFO = {
    "doji": ("Doji", "neutral", "Open and close almost equal: buyers and sellers were evenly matched that day."),
    "hammer": ("Hammer", "bullish", "After a drop, sellers pushed the price down but buyers pulled it back up by the close."),
    "shooting_star": ("Shooting star", "bearish", "After a rise, buyers pushed the price up but sellers pulled it back down by the close."),
    "bullish_engulfing": ("Bullish engulfing", "bullish", "An up day whose body fully covers the previous down day."),
    "bearish_engulfing": ("Bearish engulfing", "bearish", "A down day whose body fully covers the previous up day."),
    "three_white_soldiers": ("Three white soldiers", "bullish", "Three strong up days in a row, each closing higher."),
    "three_black_crows": ("Three black crows", "bearish", "Three strong down days in a row, each closing lower."),
}


def detect_patterns(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    body = np.abs(c - o)
    rng = h - l
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    bull = c > o
    bear = c < o
    # 5-day trend before the bar (known at that bar's open)
    prior = pd.Series(c).shift(1)
    trend5 = (prior / pd.Series(c).shift(6) - 1).to_numpy()
    def prev(a: np.ndarray) -> np.ndarray:
        return np.concatenate([[np.nan], a[:-1]])

    pb, po, pc = prev(body), prev(o), prev(c)
    prev_bull, prev_bear = prev(bull.astype(float)) == 1, prev(bear.astype(float)) == 1
    with np.errstate(invalid="ignore"):
        solid = body >= 0.6 * rng
        out = {
            "doji": (rng > 0) & (body <= 0.1 * rng),
            "hammer": (rng > 0) & (lower >= 2 * body) & (upper <= 0.25 * rng) & (body > 0.05 * rng) & (trend5 < -0.02),
            "shooting_star": (rng > 0) & (upper >= 2 * body) & (lower <= 0.25 * rng) & (body > 0.05 * rng) & (trend5 > 0.02),
            "bullish_engulfing": bull & prev_bear & (o <= pc) & (c >= po) & (body > pb),
            "bearish_engulfing": bear & prev_bull & (o >= pc) & (c <= po) & (body > pb),
        }
        s_bull = pd.Series(bull & solid)
        s_bear = pd.Series(bear & solid)
        rising = pd.Series(c).diff() > 0
        falling = pd.Series(c).diff() < 0
        out["three_white_soldiers"] = (
            (s_bull & rising).rolling(3).sum().eq(3) & ~(s_bull & rising).shift(3, fill_value=False).astype(bool)
        ).to_numpy()
        out["three_black_crows"] = (
            (s_bear & falling).rolling(3).sum().eq(3) & ~(s_bear & falling).shift(3, fill_value=False).astype(bool)
        ).to_numpy()
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in out.items()}


def pattern_report(df: pd.DataFrame, recent_bars: int) -> Dict[str, Any]:
    """Recent pattern markers plus each pattern's track record on this stock."""
    flags = detect_patterns(df)
    c = df["Close"].to_numpy()
    fwd5 = np.full(len(c), np.nan)
    fwd5[:-5] = c[5:] / c[:-5] - 1
    known = ~np.isnan(fwd5)
    base_up = float(np.mean(fwd5[known] > 0)) if known.any() else None

    stats = []
    markers = []
    start = max(0, len(df) - recent_bars)
    dates = df.index
    for key, mask in flags.items():
        name, bias, meaning = PATTERN_INFO[key]
        hits = mask & known
        n = int(hits.sum())
        up = float(np.mean(fwd5[hits] > 0)) if n else None
        stats.append({
            "key": key, "name": name, "bias": bias, "meaning": meaning,
            "count": n, "up_rate_5d": _f(up, 4), "base_up_rate_5d": _f(base_up, 4),
        })
        for i in np.flatnonzero(mask[start:]) + start:
            markers.append({"time": dates[i].strftime("%Y-%m-%d"), "key": key, "name": name, "bias": bias})
    markers.sort(key=lambda m: m["time"])
    return {"markers": markers, "stats": stats}


# --------------------------------------------------------------------------- #
# Normal odds and the similar-chart (analog) method
# --------------------------------------------------------------------------- #

def forward_returns(close: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    out[:-h] = close[h:] / close[:-h] - 1
    return out


def _quantiles(x: np.ndarray) -> Dict[str, Optional[float]]:
    if len(x) == 0:
        return {"p10": None, "p50": None, "p90": None}
    q = np.quantile(x, [0.1, 0.5, 0.9])
    return {"p10": _f(q[0], 4), "p50": _f(q[1], 4), "p90": _f(q[2], 4)}


@dataclass
class WindowFeatures:
    feats: np.ndarray       # (n_bars, dim); rows with NaN are invalid windows
    valid: np.ndarray       # (n_bars,) bool


def window_features(df: pd.DataFrame, window: int = WINDOW) -> WindowFeatures:
    """
    One vector per bar t describing the K-line of the `window` days ending at t:

    1. the cumulative log-return path, divided by the stock's volatility over
       the year before the window (so a 10% move on a calm stock and a 10% move
       on a wild one are not treated as the same shape);
    2. body / upper-wick / lower-wick of the last 5 candles, as fractions of
       their high-low range (the candle "look").
    """
    c = df["Close"].to_numpy()
    o, h, l = (df[k].to_numpy() for k in ("Open", "High", "Low"))
    r = np.diff(np.log(c), prepend=np.nan)
    sigma = pd.Series(r).shift(window).rolling(VOL_LOOKBACK, min_periods=120).std().to_numpy()

    n = len(c)
    rr = np.nan_to_num(r)
    csum = np.concatenate([[0.0], np.cumsum(rr)])
    # path[t, j] = sum r[t-window+1 .. t-window+1+j]
    idx = np.arange(n)[:, None] - window + 1 + np.arange(window)[None, :]
    ok_idx = idx >= 1
    idx_c = np.clip(idx, 0, n - 1)
    start = np.clip(np.arange(n) - window + 1, 0, n)
    path = csum[idx_c + 1] - csum[start][:, None]
    path = path / (sigma[:, None] * math.sqrt(window))
    path[~ok_idx.all(axis=1)] = np.nan

    rng = np.where(h - l > 0, h - l, np.nan)
    body = (c - o) / rng
    up = (h - np.maximum(o, c)) / rng
    lo = (np.minimum(o, c) - l) / rng
    candle = np.stack([body, up, lo], axis=1)  # (n, 3)
    blocks = [np.roll(candle, k, axis=0) for k in range(4, -1, -1)]
    cblock = np.concatenate(blocks, axis=1) * CANDLE_WEIGHT
    cblock[:4] = np.nan
    cblock = np.nan_to_num(cblock, nan=0.0)  # flat-range days count as tiny bodies

    feats = np.concatenate([path, cblock], axis=1)
    valid = np.isfinite(feats).all(axis=1)
    return WindowFeatures(feats=feats, valid=valid)


def _pick_neighbors(dist: np.ndarray, cand: np.ndarray, k: int, gap: int) -> np.ndarray:
    """Closest candidates, keeping chosen windows at least `gap` days apart."""
    order = cand[np.argsort(dist[cand], kind="stable")]
    chosen: List[int] = []
    taken = np.zeros(len(dist), dtype=bool)
    for i in order:
        if taken[i]:
            continue
        chosen.append(int(i))
        taken[max(0, i - gap + 1): i + gap] = True
        if len(chosen) >= k:
            break
    return np.asarray(chosen, dtype=int)


def _shrunk_prob(ups: int, n: int, prior: float) -> float:
    return (ups + SHRINK * prior) / (n + SHRINK)


def analog_odds(wf: WindowFeatures, t: int, fwd: Dict[str, np.ndarray],
                k: int = N_NEIGHBORS) -> Dict[str, Any]:
    """Odds at bar t from the most similar past windows whose outcome was known at t."""
    if not wf.valid[t]:
        return {"available": False, "reason": "not enough history for this stock"}
    q = wf.feats[t]
    dist = np.sqrt(np.nansum((wf.feats - q) ** 2, axis=1))
    out: Dict[str, Any] = {"available": True, "horizons": {}}
    for key, h in HORIZONS.items():
        # outcome must be known at t, and the window must not overlap today's
        last_ok = min(t - h, t - WINDOW)
        cand = np.flatnonzero(wf.valid[: last_ok + 1])
        past = fwd[key][: t - h + 1]
        past = past[~np.isnan(past)]
        prior = float(np.mean(past > 0)) if len(past) else 0.5
        nb = _pick_neighbors(dist, cand, k, MIN_GAP) if len(cand) else np.array([], dtype=int)
        if len(nb) < MIN_NEIGHBORS:
            out["horizons"][key] = {"available": False, "n": int(len(nb)), "prior": _f(prior, 4)}
            continue
        y = fwd[key][nb]
        ups = int(np.sum(y > 0))
        out["horizons"][key] = {
            "available": True,
            "n": int(len(nb)),
            "ups": ups,
            "prob_up": _f(_shrunk_prob(ups, len(nb), prior), 4),
            "raw_prob_up": _f(ups / len(nb), 4),
            "prior": _f(prior, 4),
            "range": _quantiles(y),
            "neighbors": nb,
        }
    return out


def track_record(df: pd.DataFrame, wf: WindowFeatures, fwd: Dict[str, np.ndarray],
                 years: int = 3, step: int = 5) -> Dict[str, Any]:
    """
    Walk-forward check of the analog odds over the last `years` years: at each
    test date only earlier data is used. Compares the Brier score (mean squared
    error of a probability) against simply using the normal odds. "passed" needs a
    lower Brier score and the month-block bootstrap win share the model gate uses
    (kline_model.bootstrap), because weekly test dates with 1-3 month outcomes overlap.
    """
    n = len(df)
    first = max(0, n - years * TRADING_DAYS)
    out: Dict[str, Any] = {}
    collected: Dict[str, tuple[list, list, list, list]] = {k: ([], [], [], []) for k in HORIZONS}
    for t in range(first, n - min(HORIZONS.values()), step):
        res = analog_odds(wf, t, fwd, k=N_NEIGHBORS)
        if not res.get("available"):
            continue
        for key in HORIZONS:
            hz = res["horizons"].get(key)
            outcome = fwd[key][t]
            if not hz or not hz.get("available") or np.isnan(outcome):
                continue
            ps, bs, ys, ds = collected[key]
            ps.append(hz["prob_up"])
            bs.append(hz["prior"])
            ys.append(1.0 if outcome > 0 else 0.0)
            ds.append(df.index[t].to_datetime64())
    for key in HORIZONS:
        ps, bs, ys, ds = collected[key]
        if len(ys) < 20:
            out[key] = {"available": False, "n": len(ys)}
            continue
        p, b, y = (np.asarray(v, dtype=float) for v in (ps, bs, ys))
        brier_m = float(np.mean((p - y) ** 2))
        brier_b = float(np.mean((b - y) ** 2))
        boot = month_block_bootstrap(p, b, y, np.asarray(ds, dtype="datetime64[D]"),
                                     block_months=BLOCK_MONTHS[key], seed=0)
        out[key] = {
            "available": True,
            "n": int(len(y)),
            "brier_model": _f(brier_m, 5),
            "brier_normal": _f(brier_b, 5),
            "skill": _f(1 - brier_m / brier_b, 4) if brier_b > 0 else None,
            "hit_rate": _f(np.mean((p > 0.5) == (y == 1)), 4),
            "normal_hit_rate": _f(np.mean((b > 0.5) == (y == 1)), 4),
            "win_share": _f(boot["win_share"], 4),
            "passed": bool(brier_m < brier_b and boot["win_share"] >= MIN_BOOT_WIN),
            "from": df.index[first].strftime("%Y-%m-%d"),
        }
    return out


# Fewer known outcomes than a year of trading days (overlapping, so far fewer independent ones) is too
# little to call a stock's normal odds; the page then shows no figure rather than e.g. "100%".
MIN_NORMAL_OUTCOMES = TRADING_DAYS


class TooShortError(ValueError):
    """The price history is too short to analyze."""


def normal_odds(fwd: Dict[str, np.ndarray]) -> Dict[str, Any]:
    out = {}
    for key, arr in fwd.items():
        x = arr[~np.isnan(arr)]
        out[key] = {
            "n": int(len(x)),
            "prob_up": _f(np.mean(x > 0), 4) if len(x) >= MIN_NORMAL_OUTCOMES else None,
            "range": _quantiles(x),
        }
    return out


def similar_chart_examples(df: pd.DataFrame, odds: Dict[str, Any], t: int, limit: int = 6) -> List[Dict[str, Any]]:
    """Closest past windows (for the 1-month horizon), with their paths for mini charts."""
    hz = odds.get("horizons", {}).get("1m") if odds.get("available") else None
    if not hz or not hz.get("available"):
        return []
    c = df["Close"].to_numpy()
    dates = df.index
    after = HORIZONS["1m"]
    out = []
    for i in hz["neighbors"][:limit]:
        s = i - WINDOW + 1
        base = c[i]
        out.append({
            "start": dates[s].strftime("%Y-%m-%d"),
            "end": dates[i].strftime("%Y-%m-%d"),
            "before": [_f(v / base - 1, 4) for v in c[s: i + 1]],
            "after": [_f(v / base - 1, 4) for v in c[i: i + after + 1]],
            "result_1m": _f(c[i + after] / base - 1, 4),
        })
    return out


def today_path(df: pd.DataFrame) -> List[Optional[float]]:
    c = df["Close"].to_numpy()[-WINDOW:]
    return [_f(v / c[-1] - 1, 4) for v in c]


# --------------------------------------------------------------------------- #
# Plain-language readings and risk
# --------------------------------------------------------------------------- #

def readings(df: pd.DataFrame, ind: pd.DataFrame) -> List[Dict[str, Any]]:
    c = df["Close"]
    last = c.iloc[-1]
    row = ind.iloc[-1]
    out: List[Dict[str, Any]] = []

    s50, s200 = row["sma50"], row["sma200"]
    if pd.notna(s50) and pd.notna(s200):
        above50, above200 = last > s50, last > s200
        if above50 and above200:
            tone, text = "positive", "The price is above both its 50-day and 200-day averages: the trend has been up."
        elif not above50 and not above200:
            tone, text = "negative", "The price is below both its 50-day and 200-day averages: the trend has been down."
        else:
            tone, text = "neutral", "The price is between its 50-day and 200-day averages: the trend is mixed."
        golden = s50 > s200
        out.append({
            "key": "trend", "title": "Trend", "tone": tone, "term": "moving_average",
            "text": text + (" The 50-day average is above the 200-day (a \"golden cross\" state)." if golden
                            else " The 50-day average is below the 200-day (a \"death cross\" state)."),
        })

    r = row["rsi14"]
    if pd.notna(r):
        if r >= 70:
            tone, text = "negative", f"RSI is {r:.0f}: the stock has risen fast recently and is often called \"overbought\". Fast rises sometimes cool off."
        elif r <= 30:
            tone, text = "positive", f"RSI is {r:.0f}: the stock has fallen fast recently and is often called \"oversold\". Fast drops sometimes bounce."
        else:
            tone, text = "neutral", f"RSI is {r:.0f}: recent ups and downs are fairly balanced."
        out.append({"key": "rsi", "title": "Momentum (RSI)", "tone": tone, "text": text, "term": "rsi"})

    window = c.iloc[-TRADING_DAYS:]
    hi = window.max()
    off = last / hi - 1
    out.append({
        "key": "high52", "title": "Distance from 1-year high", "term": "52_week_high",
        "tone": "neutral" if off > -0.1 else "negative",
        "text": ("The price is at or near its highest level of the past year." if off > -0.02
                 else f"The price is {abs(off):.0%} below its highest level of the past year."),
    })

    ret = np.log(c).diff()
    vol_now = ret.iloc[-21:].std() * math.sqrt(TRADING_DAYS)
    vol_hist = ret.rolling(21).std().iloc[-TRADING_DAYS * 3:].median() * math.sqrt(TRADING_DAYS)
    if pd.notna(vol_now) and pd.notna(vol_hist) and vol_hist > 0:
        ratio = vol_now / vol_hist
        if ratio > 1.4:
            tone, text = "negative", "Daily swings this month are much bigger than usual for this stock."
        elif ratio < 0.7:
            tone, text = "neutral", "Daily swings this month are smaller than usual for this stock: it has been calm."
        else:
            tone, text = "neutral", "Daily swings this month are about normal for this stock."
        out.append({"key": "volatility", "title": "How bumpy lately", "tone": tone, "text": text, "term": "volatility"})

    va = ind["vol_avg20"].iloc[-1]
    v = df["Volume"].iloc[-1]
    if pd.notna(va) and va > 0 and v > 0:
        vr = v / va
        if vr > 1.8:
            text = f"Trading volume on the last day was {vr:.1f}x the 20-day average: unusually many shares changed hands."
        elif vr < 0.5:
            text = "Trading volume on the last day was well below average: a quiet day."
        else:
            text = "Trading volume on the last day was close to average."
        out.append({"key": "volume", "title": "Trading activity", "tone": "neutral", "text": text, "term": "volume"})
    return out


def _max_drawdown(c: pd.Series) -> float:
    return float((c / c.cummax() - 1).min())


def risk_profile(df: pd.DataFrame, bench: Optional[pd.DataFrame]) -> Dict[str, Any]:
    c = df["Close"]
    ret = np.log(c).diff().dropna()
    last_year = ret.iloc[-TRADING_DAYS:]
    ann_vol = float(last_year.std() * math.sqrt(TRADING_DAYS))
    if ann_vol < 0.20:
        level = "Lower"
    elif ann_vol < 0.35:
        level = "Medium"
    elif ann_vol < 0.55:
        level = "High"
    else:
        level = "Very high"
    five = c.iloc[-TRADING_DAYS * 5:]
    m21 = (five / five.shift(21) - 1).dropna()
    growth = {}
    for label, n in (("1y", TRADING_DAYS), ("3y", TRADING_DAYS * 3), ("5y", TRADING_DAYS * 5)):
        if len(c) > n:
            growth[label] = _f(1000 * c.iloc[-1] / c.iloc[-n - 1], 2)
    out: Dict[str, Any] = {
        "level": level,
        "annual_volatility": _f(ann_vol, 4),
        "typical_day_move": _f(float(np.expm1(last_year.abs()).mean()), 4),
        "max_drawdown_5y": _f(_max_drawdown(five), 4),
        "current_drawdown": _f(float(c.iloc[-1] / c.max() - 1), 4),
        "worst_month_5y": _f(float(m21.min()), 4) if len(m21) else None,
        "growth_of_1000": growth,
        "benchmark": None,
    }
    if bench is not None and len(bench) > TRADING_DAYS:
        # Align the benchmark to the stock's trading days so both cover the same periods.
        b = bench["Close"].reindex(c.index).ffill().dropna()
        br = np.log(b).diff().dropna()
        joined = pd.concat([ret, br], axis=1, join="inner").iloc[-TRADING_DAYS:]
        joined.columns = ["s", "b"]
        beta = None
        if len(joined) > 60 and joined["b"].var() > 0:
            beta = float(joined.cov().iloc[0, 1] / joined["b"].var())
        bgrowth = {}
        for label, n in (("1y", TRADING_DAYS), ("3y", TRADING_DAYS * 3), ("5y", TRADING_DAYS * 5)):
            if label in growth and len(b) > n:
                bgrowth[label] = _f(1000 * b.iloc[-1] / b.iloc[-n - 1], 2)
        bench_vol = float(br.iloc[-TRADING_DAYS:].std() * math.sqrt(TRADING_DAYS))
        out["benchmark"] = {
            "symbol": BENCHMARK,
            "name": f"S&P 500 ({BENCHMARK})",
            "annual_volatility": _f(bench_vol, 4),
            "vol_ratio": _f(ann_vol / bench_vol, 3) if bench_vol > 0 else None,
            "beta": _f(beta, 3),
            "growth_of_1000": bgrowth,
        }
    return out


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #

def analyze(df: pd.DataFrame, bench: Optional[pd.DataFrame] = None, chart_years: int = 5,
            with_track_record: bool = True) -> Dict[str, Any]:
    if len(df) < 60:
        raise TooShortError("not enough price history (need at least 60 trading days)")
    ind = indicators(df)
    c = df["Close"].to_numpy()
    fwd = {k: forward_returns(c, h) for k, h in HORIZONS.items()}
    wf = window_features(df)
    t = len(df) - 1
    odds = analog_odds(wf, t, fwd)
    examples = similar_chart_examples(df, odds, t)
    if odds.get("available"):
        for hz in odds["horizons"].values():
            hz.pop("neighbors", None)

    n_chart = min(len(df), chart_years * TRADING_DAYS)
    view = df.iloc[-n_chart:]
    iv = ind.iloc[-n_chart:]
    times = [d.strftime("%Y-%m-%d") for d in view.index]
    bars = [
        {"time": tm, "open": _f(o, 4), "high": _f(h, 4), "low": _f(l, 4), "close": _f(cl, 4), "volume": _f(v, 0)}
        for tm, o, h, l, cl, v in zip(times, view["Open"], view["High"], view["Low"], view["Close"], view["Volume"])
    ]
    last, prev = df["Close"].iloc[-1], df["Close"].iloc[-2]
    return {
        "as_of": times[-1],
        "last_close": _f(last, 4),
        "change_1d": _f(last / prev - 1, 4),
        "history_start": df.index[0].strftime("%Y-%m-%d"),
        "history_days": int(len(df)),
        "bars": bars,
        "indicators": {"time": times, **{k: _series(iv[k]) for k in iv.columns}},
        "patterns": pattern_report(df, recent_bars=n_chart),
        "normal_odds": normal_odds(fwd),
        "similar_odds": odds,
        "similar_examples": examples,
        "today_path": today_path(df),
        "track_record": track_record(df, wf, fwd) if with_track_record else None,
        "readings": readings(df, ind),
        "risk": risk_profile(df, bench),
        "horizons": [{"key": k, "label": HORIZON_LABELS[k], "days": h} for k, h in HORIZONS.items()],
        "method": {"window": WINDOW, "neighbors": N_NEIGHBORS, "min_gap": MIN_GAP, "shrink": SHRINK},
    }


def compare(closes: Dict[str, pd.Series]) -> Dict[str, Any]:
    """Correlation and volatility for a watchlist: how much the picks move together."""
    frame = pd.concat({k: np.log(v).diff() for k, v in closes.items()}, axis=1, join="inner").dropna()
    frame = frame.iloc[-TRADING_DAYS:]
    syms: Sequence[str] = list(frame.columns)
    if len(frame) < 60 or len(syms) < 2:
        return {"available": False, "symbols": list(syms)}
    corr = frame.corr().to_numpy()
    vols = frame.std().to_numpy() * math.sqrt(TRADING_DAYS)
    eq = frame.mean(axis=1)
    port_vol = float(eq.std() * math.sqrt(TRADING_DAYS))
    off = corr[~np.eye(len(syms), dtype=bool)]
    return {
        "available": True,
        "symbols": list(syms),
        "correlation": [[_f(x, 3) for x in row] for row in corr],
        "volatility": [_f(v, 4) for v in vols],
        "equal_weight_volatility": _f(port_vol, 4),
        "average_volatility": _f(float(vols.mean()), 4),
        "average_correlation": _f(float(off.mean()), 3),
        "days": int(len(frame)),
    }
