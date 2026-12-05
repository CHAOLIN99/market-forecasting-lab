"""
Download and cache the training universe, the SPY market series and the VIX.

Run on a machine with internet (e.g. the cluster login node); compute nodes read the cache only.

    python -m kline_model.data                       # fetch missing tickers
    python -m kline_model.data --refresh             # re-download everything
    python -m kline_model.data --universe my.txt     # different ticker list

Prices come from api.providers (PRICE_PROVIDER=yfinance|tiingo). VIX comes from FRED (VIXCLS),
which is public-domain data and needs no key.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "universe"
UNIVERSE_FILE = Path(__file__).resolve().parent / "universe.txt"
MARKET = "SPY"
YEARS = 30
FRED_VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"


def read_universe(path: Path = UNIVERSE_FILE) -> List[str]:
    out = []
    for line in path.read_text().splitlines():
        t = line.split("#", 1)[0].strip().upper()
        if t and t not in out:
            out.append(t)
    return out


def price_path(ticker: str) -> Path:
    return CACHE / f"{ticker.replace('^', '_')}.parquet"


def fetch_vix(timeout: float = 30.0) -> pd.Series:
    with urllib.request.urlopen(FRED_VIX_URL, timeout=timeout) as resp:
        raw = pd.read_csv(io.StringIO(resp.read().decode("utf-8")), index_col=0, parse_dates=True)
    s = pd.to_numeric(raw.iloc[:, 0], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).normalize()
    s.name = "VIX"
    return s


def load_prices(ticker: str) -> Optional[pd.DataFrame]:
    p = price_path(ticker)
    return pd.read_parquet(p) if p.exists() else None


def load_vix() -> Optional[pd.Series]:
    p = CACHE / "_VIX.parquet"
    return pd.read_parquet(p)["VIX"] if p.exists() else None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=UNIVERSE_FILE)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tickers (quick local runs)")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from api.providers import ProviderError, make_provider

    provider = make_provider()
    CACHE.mkdir(parents=True, exist_ok=True)
    tickers = read_universe(args.universe)
    if args.limit:
        tickers = tickers[: args.limit]
    if MARKET not in tickers:
        tickers.insert(0, MARKET)

    failed = []
    for i, t in enumerate(tickers, 1):
        p = price_path(t)
        if p.exists() and not args.refresh:
            continue
        try:
            df = provider.history(t, YEARS)
            df.to_parquet(p)
            print(f"[{i}/{len(tickers)}] {t}: {len(df)} bars from {df.index[0].date()}")
        except ProviderError as exc:
            failed.append(t)
            print(f"[{i}/{len(tickers)}] {t}: FAILED ({exc})")
        time.sleep(0.2)

    vix_path = CACHE / "_VIX.parquet"
    if args.refresh or not vix_path.exists():
        fetch_vix().to_frame().to_parquet(vix_path)
        print("VIX saved")
    if failed:
        print("Failed:", ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
