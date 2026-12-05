"""
Download and cache the training universe, the SPY market series, the VIX and the context series
that docs/kline_data_plan.md screens as candidate inputs.

Run on a machine with internet (e.g. the cluster login node); compute nodes read the cache only.

    python -m kline_model.data                       # fetch missing tickers
    python -m kline_model.data --refresh             # re-download everything
    python -m kline_model.data --universe my.txt     # different ticker list

Prices come from api.providers (PRICE_PROVIDER=yfinance|tiingo). VIX, Treasury yields, the Baa
credit spread and oil come from FRED, which is public-domain data and needs no key. The dollar index
and gold futures come from Yahoo only (development data). Every saved file gets an entry in
_manifest.json: source, retrieval time, first and last date, rows.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "universe"
UNIVERSE_FILE = Path(__file__).resolve().parent / "universe.txt"
MARKET = "SPY"
YEARS = 30
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
MANIFEST = CACHE / "_manifest.json"
TRAIN_ONLY = "train-only"
NO_BEAT = "no-beat"
MARKS = (TRAIN_ONLY, NO_BEAT)
# context name -> FRED series id; values are as published for the reference date (lag them before use)
FRED_CONTEXT: Dict[str, str] = {
    "VIX": "VIXCLS",
    "DGS10": "DGS10",
    "DGS3MO": "DGS3MO",
    "BAA10Y": "BAA10Y",
    "OIL": "DCOILWTICO",
}
# context name -> Yahoo symbol (no licensed source yet: screening only)
YAHOO_CONTEXT: Dict[str, str] = {"DOLLAR": "DX-Y.NYB", "GOLD": "GC=F"}


def _universe_lines(path: Path) -> List[tuple[str, frozenset]]:
    """(ticker, marks) for each listed ticker, in file order."""
    out: List[tuple[str, frozenset]] = []
    seen = set()
    for n, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        marks = frozenset(parts[1:])
        if len(marks) != len(parts) - 1 or not marks <= set(MARKS):
            raise ValueError(f"{path.name} line {n}: expected a ticker followed by any of {', '.join(MARKS)}, "
                             f"got {line.strip()!r}")
        t = parts[0].upper()
        if t not in seen:
            seen.add(t)
            out.append((t, marks))
    return out


def read_universe(path: Path = UNIVERSE_FILE) -> List[str]:
    """Every ticker the model trains on."""
    return [t for t, _ in _universe_lines(path)]


def read_served(path: Path = UNIVERSE_FILE) -> List[str]:
    """Tickers the site may give model odds for (everything not marked train-only)."""
    return [t for t, marks in _universe_lines(path) if TRAIN_ONLY not in marks]


def read_no_beat(path: Path = UNIVERSE_FILE) -> List[str]:
    """Tickers with no "beats the S&P 500" outcome: SPY itself and funds that track the whole market."""
    return [t for t, marks in _universe_lines(path) if NO_BEAT in marks]


def price_path(ticker: str) -> Path:
    return CACHE / f"{ticker.replace('^', '_')}.parquet"


def context_path(name: str) -> Path:
    return CACHE / f"_{name}.parquet"


def parse_fred_csv(text: str, name: str) -> pd.Series:
    """FRED's CSV marks missing days with '.'; those rows are dropped, not filled."""
    raw = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True)
    s = pd.to_numeric(raw.iloc[:, 0], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).normalize()
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        raise ValueError(f"FRED series {name}: dates are duplicated or out of order")
    s.name = name
    return s


def fetch_fred(series_id: str, name: str, timeout: float = 30.0) -> pd.Series:
    resp = httpx.get(FRED_URL.format(series_id), timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return parse_fred_csv(resp.text, name)


def fetch_vix(timeout: float = 30.0) -> pd.Series:
    return fetch_fred(FRED_CONTEXT["VIX"], "VIX", timeout)


def load_prices(ticker: str) -> Optional[pd.DataFrame]:
    p = price_path(ticker)
    return pd.read_parquet(p) if p.exists() else None


def load_context(name: str) -> Optional[pd.Series]:
    p = context_path(name)
    return pd.read_parquet(p)[name] if p.exists() else None


def load_vix() -> Optional[pd.Series]:
    return load_context("VIX")


def _record(manifest: Dict[str, Dict], key: str, source: str, index: pd.DatetimeIndex) -> None:
    manifest[key] = {
        "source": source,
        "retrieved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "first": str(index[0].date()),
        "last": str(index[-1].date()),
        "rows": int(len(index)),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=UNIVERSE_FILE)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tickers (quick local runs)")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from api.providers import ProviderError, YFinanceProvider, make_provider

    provider = make_provider()
    CACHE.mkdir(parents=True, exist_ok=True)
    tickers = read_universe(args.universe)
    if args.limit:
        tickers = tickers[: args.limit]
    if MARKET not in tickers:
        tickers.insert(0, MARKET)

    manifest: Dict[str, Dict] = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    failed = []
    for i, t in enumerate(tickers, 1):
        p = price_path(t)
        if p.exists() and not args.refresh:
            continue
        try:
            df = provider.history(t, YEARS)
            df.to_parquet(p)
            _record(manifest, t, provider.name, df.index)
            print(f"[{i}/{len(tickers)}] {t}: {len(df)} bars from {df.index[0].date()}")
        except ProviderError as exc:
            failed.append(t)
            print(f"[{i}/{len(tickers)}] {t}: FAILED ({exc})")
        time.sleep(0.2)

    for name, series_id in FRED_CONTEXT.items():
        p = context_path(name)
        if p.exists() and not args.refresh:
            continue
        try:
            s = fetch_fred(series_id, name)
        except (httpx.HTTPError, ValueError) as exc:
            failed.append(name)
            print(f"{name} (FRED {series_id}): FAILED ({exc})")
            continue
        s.to_frame().to_parquet(p)
        _record(manifest, name, f"FRED {series_id}", s.index)
        print(f"{name} (FRED {series_id}): {len(s)} days from {s.index[0].date()}")

    yahoo = YFinanceProvider()
    for name, symbol in YAHOO_CONTEXT.items():
        p = context_path(name)
        if p.exists() and not args.refresh:
            continue
        try:
            s = yahoo.history(symbol, YEARS)["Close"].rename(name)
        except ProviderError as exc:
            failed.append(name)
            print(f"{name} (Yahoo {symbol}): FAILED ({exc})")
            continue
        s.to_frame().to_parquet(p)
        _record(manifest, name, f"Yahoo {symbol}", s.index)
        print(f"{name} (Yahoo {symbol}): {len(s)} days from {s.index[0].date()}")

    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    if failed:
        print("Failed:", ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
