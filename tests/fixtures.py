"""Deterministic synthetic prices and a matching price provider, shared by the tests and the
browser tests' API server (tests/e2e_api.py), so neither needs the network."""

from __future__ import annotations

import zlib
from typing import List

import numpy as np
import pandas as pd

from api.providers import SearchHit, TickerNotFound

UNKNOWN_TICKER = "NOPE"


def synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.02, n)
    close = 50 * np.exp(np.cumsum(r))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


class SyntheticProvider:
    name = "synthetic"
    license_note = "Synthetic test data."

    def __init__(self, n: int = 1500) -> None:
        self.n = n

    def history(self, ticker: str, years: int) -> pd.DataFrame:
        if ticker == UNKNOWN_TICKER:
            raise TickerNotFound(ticker)
        return synthetic(self.n, seed=zlib.crc32(ticker.encode()) % 1000)  # stable across runs

    def search(self, query: str, limit: int = 8) -> List[SearchHit]:
        hits = [SearchHit("AAPL", "Apple Inc.", "NASDAQ", "EQUITY"), SearchHit("SPY", "SPDR S&P 500 ETF", "NYSE", "ETF")]
        q = query.lower()
        return [h for h in hits if q in h.symbol.lower() or q in h.name.lower()][:limit]

    def display_name(self, ticker: str) -> str:
        return f"{ticker} Inc."
