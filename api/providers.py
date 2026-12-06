"""
Price data for the site: daily OHLCV bars and a ticker search from Yahoo Finance via yfinance
(free, no key). Yahoo's terms allow personal use and do not license redistribution; the owner
accepts that for this personal project (2026-12-06). Another source can replace YFinanceProvider
by implementing PriceProvider.

Every provider returns a DataFrame indexed by date (tz-naive, ascending) with
columns Open, High, Low, Close, Volume, where prices are split/dividend adjusted.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Protocol

import pandas as pd
from zoneinfo import ZoneInfo

log = logging.getLogger("api")

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


class ProviderError(RuntimeError):
    """Raised when a provider cannot return data for a request."""


class TickerNotFound(ProviderError):
    """Raised when the provider has no data for a ticker."""


@dataclass
class SearchHit:
    symbol: str
    name: str
    exchange: str
    kind: str  # "EQUITY", "ETF", ...

    def to_dict(self) -> Dict[str, str]:
        return {"symbol": self.symbol, "name": self.name, "exchange": self.exchange, "kind": self.kind}


class PriceProvider(Protocol):
    name: str
    license_note: str

    def history(self, ticker: str, years: int) -> pd.DataFrame: ...

    def search(self, query: str, limit: int = 8) -> List[SearchHit]: ...

    def display_name(self, ticker: str) -> str: ...


class TTLCache:
    """Small thread-safe TTL cache so repeated page loads don't refetch."""

    def __init__(self, ttl: float, max_items: int = 512) -> None:
        self.ttl = ttl
        self.max_items = max_items
        self._data: Dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get_or_set(self, key: Any, fn: Callable[[], Any], keep: Callable[[Any], bool] = lambda v: True) -> Any:
        """Return the cached value or compute it; exceptions and values failing `keep` are not cached."""
        now = time.monotonic()
        with self._lock:
            hit = self._data.get(key)
            if hit and now - hit[0] < self.ttl:
                return hit[1]
        value = fn()
        if not keep(value):
            return value
        with self._lock:
            if len(self._data) >= self.max_items:
                oldest = min(self._data, key=lambda k: self._data[k][0])
                self._data.pop(oldest, None)
            self._data[key] = (now, value)
        return value


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[c for c in OHLCV if c in df.columns]].copy()
    if set(df.columns) != set(OHLCV):
        raise ProviderError("provider returned incomplete OHLCV columns")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]
    df["Volume"] = df["Volume"].fillna(0)
    return df.astype(float)


def _drop_unfinished_day(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance includes today's still-forming bar during market hours; analysis uses closed days only."""
    now = pd.Timestamp.now(tz=ZoneInfo("America/New_York"))
    session_over = (now.hour, now.minute) >= (16, 15)
    if len(df) and df.index[-1] == now.normalize().tz_localize(None) and not session_over:
        return df.iloc[:-1]
    return df


class YFinanceProvider:
    name = "yfinance"
    license_note = "Prices from Yahoo Finance (via yfinance) for a personal, non-commercial project."

    def __init__(self) -> None:
        self._hist = TTLCache(ttl=15 * 60, max_items=128)
        self._names = TTLCache(ttl=24 * 3600)

    def history(self, ticker: str, years: int) -> pd.DataFrame:
        def fetch() -> pd.DataFrame:
            import yfinance as yf

            start = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
            try:
                raw = yf.Ticker(ticker).history(start=start, interval="1d", auto_adjust=True)
            except Exception as exc:  # network / parsing issues
                raise ProviderError(f"history failed for {ticker}: {exc}") from exc
            if raw is None or raw.empty:
                raise TickerNotFound(ticker)
            return _drop_unfinished_day(_clean(raw))

        return self._hist.get_or_set((ticker, years), fetch)

    def search(self, query: str, limit: int = 8) -> List[SearchHit]:
        import yfinance as yf

        try:
            quotes = yf.Search(query, max_results=limit, news_count=0).quotes
        except Exception as exc:  # network / parsing issues
            raise ProviderError(f"search failed: {exc}") from exc
        hits = []
        for q in quotes:
            kind = q.get("quoteType", "")
            if kind not in ("EQUITY", "ETF"):
                continue
            hits.append(
                SearchHit(
                    symbol=q.get("symbol", ""),
                    name=q.get("shortname") or q.get("longname") or q.get("symbol", ""),
                    exchange=q.get("exchDisp") or q.get("exchange", ""),
                    kind=kind,
                )
            )
        return hits[:limit]

    def display_name(self, ticker: str) -> str:
        def fetch() -> str:
            try:
                for hit in self.search(ticker, limit=5):
                    if hit.symbol.upper() == ticker.upper():
                        return hit.name
            except ProviderError as exc:
                log.warning("name lookup for %s failed; showing the ticker: %s", ticker, exc)
            return ticker

        return self._names.get_or_set(ticker, fetch)
