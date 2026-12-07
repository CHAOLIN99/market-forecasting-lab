"""
K-line analyzer API.

Run (development):   uvicorn api.main:app --reload --port 8000
Run (production):    uvicorn api.main:app --host 0.0.0.0 --port 8000
                     (serves the built React app from web/dist when it exists)

Environment:
    ALLOWED_ORIGINS    comma-separated CORS origins (default: none; same-origin only)
    RATE_LIMIT_PER_MIN requests per minute per client IP for /api/* (default 60)
    TRUST_PROXY        "1" to read the client IP from X-Forwarded-For (behind a proxy)
    KLINE_MODEL_DIR    trained model directory (default saved_models/kline)
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import defaultdict, deque
from functools import partial
from pathlib import Path
from typing import Any, Deque, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api import analysis
from api.providers import ProviderError, TickerNotFound, TTLCache, YFinanceProvider
from kline_model.data import FRED_CONTEXT, MARKET as BENCHMARK, fetch_fred
from kline_model.features import MODEL_CONTEXT
from kline_model.inference import get_forecaster

log = logging.getLogger("api")
ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
HISTORY_YEARS = 25
MAX_COMPARE = 10
# US listings only (prices are shown in USD); class shares use "-" (BRK-B).
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-]{0,9}$")
DISCLAIMER = (
    "Educational information, not financial advice. Odds describe what happened in the past "
    "and do not guarantee future results."
)

app = FastAPI(title="K-line Analyzer", docs_url="/api/docs", openapi_url="/api/openapi.json")
provider = YFinanceProvider()
# Sized for Render's 512 MB free plan: an analysis is about 1 MB.
_analysis_cache = TTLCache(ttl=15 * 60, max_items=64)
_search_cache = TTLCache(ttl=60 * 60, max_items=512)
_context_cache = TTLCache(ttl=6 * 3600, max_items=len(MODEL_CONTEXT))
CONTEXT_RETRY_SECONDS = 5 * 60
_context_failed_at = -math.inf

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"], allow_headers=[])


# --------------------------------------------------------------------------- #
# Basic per-IP rate limit (in-memory; use a shared store if you run >1 worker)
# --------------------------------------------------------------------------- #

RATE = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
TRUST_PROXY = os.environ.get("TRUST_PROXY") == "1"
_hits: Dict[str, Deque[float]] = defaultdict(deque)
_hits_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    if TRUST_PROXY:
        # Proxies append the address they saw, so the rightmost entry is the one our
        # proxy added; entries to its left are client-controlled and can be spoofed.
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def limits_and_headers(request: Request, call_next):
    if request.url.path.startswith("/api/") and RATE > 0:
        ip = _client_ip(request)
        now = time.monotonic()
        with _hits_lock:
            q = _hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= RATE:
                return JSONResponse({"detail": "Too many requests. Please wait a minute."}, status_code=429)
            q.append(now)
            if len(_hits) > 10_000:  # drop clients idle for over a minute
                for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
                    _hits.pop(k, None)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _norm_ticker(raw: str) -> str:
    t = raw.strip().upper()
    if not TICKER_RE.match(t):
        raise HTTPException(status_code=400, detail="That doesn't look like a stock ticker.")
    return t


def _history(ticker: str) -> pd.DataFrame:
    try:
        return provider.history(ticker, HISTORY_YEARS)
    except TickerNotFound:
        raise HTTPException(status_code=404, detail=f"No price data found for {ticker}.") from None
    except ProviderError:
        log.exception("price history failed for %s", ticker)
        raise HTTPException(status_code=502, detail="Price data is unavailable right now. Please try again shortly.") from None


def _benchmark() -> pd.DataFrame | None:
    try:
        return provider.history(BENCHMARK, HISTORY_YEARS)
    except ProviderError:
        log.exception("benchmark history failed")
        return None


def _context() -> Dict[str, pd.Series] | None:
    """The FRED series the model reads, or None if any of them can't be downloaded."""
    global _context_failed_at
    # After a failed download, wait before trying FRED again, so an outage doesn't make every
    # covered-stock request wait on timeouts.
    if time.monotonic() - _context_failed_at < CONTEXT_RETRY_SECONDS:
        return None
    out = {}
    for name in MODEL_CONTEXT:
        try:
            out[name] = _context_cache.get_or_set(name, partial(fetch_fred, FRED_CONTEXT[name], name, timeout=10.0))
        except Exception:
            log.exception("%s download failed", name)
            _context_failed_at = time.monotonic()
            return None
    return out


def _model_forecast(ticker: str, df: pd.DataFrame, bench: pd.DataFrame | None) -> Dict[str, Any]:
    """Up/down odds from the trained K-line model, or the reason they are not available."""
    fc = get_forecaster()
    if fc is None:
        return {"status": "not_deployed"}
    if not fc.covers(ticker):
        return fc.not_covered()
    context = _context()
    if bench is None or context is None:
        return {"status": "unavailable", "message": "Market data the model needs is unavailable right now."}
    try:
        return fc.forecast(df, bench, context)
    except Exception:
        log.exception("model forecast failed")
        return {"status": "unavailable", "message": "The model could not run for this stock."}


def _test_check_for(
    prob_up: float,
    bins: List[Dict[str, Any]],
    val_end: str | None,
    test_last_date: str | None,
) -> Dict[str, Any] | None:
    """Pick the test-period reliability bin that contains prob_up. Display-only; never alters odds."""
    if not bins or val_end is None or test_last_date is None:
        return None
    chosen: Dict[str, Any] | None = None
    for i, b in enumerate(bins):
        lo, hi = b["from"], b["to"]
        # Last bin's upper edge is inclusive so a probability of exactly 1.0 still matches.
        if lo <= prob_up < hi or (i == len(bins) - 1 and lo <= prob_up <= hi):
            chosen = b
            break
    if chosen is None or chosen["count"] < 1000:
        return None
    test_from = (pd.Timestamp(val_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return {
        "from": chosen["from"],
        "to": chosen["to"],
        "actual_up": chosen["actual_up"],
        "count": chosen["count"],
        "test_from": test_from,
        "test_to": test_last_date,
    }


def _one_normal_odds(result: Dict[str, Any]) -> None:
    """Every card shows the same normal odds: the model's blend (the figure its test scored) when the
    model ran for this stock, otherwise the stock's whole-history rate from analysis.normal_odds."""
    m = result["model"]
    trained = m.get("trained") or {}
    for key, no in result["normal_odds"].items():
        hz = m.get("horizons", {}).get(key) if m.get("status") == "ok" else None
        if hz is not None and hz.get("normal_odds") is not None:
            no["prob_up"] = hz["normal_odds"]
            no["source"] = "blend"
            bins = (hz.get("test") or {}).get("normal_reliability") or []
            no["test_check"] = _test_check_for(
                no["prob_up"], bins, trained.get("val_end"), trained.get("test_last_date"))
        else:
            no["source"] = "history"
            no["test_check"] = None


def _analyze(ticker: str) -> Dict[str, Any]:
    def run() -> Dict[str, Any]:
        df = _history(ticker)
        bench = _benchmark()
        try:
            result = analysis.analyze(df, bench)
        except analysis.TooShortError:
            raise HTTPException(status_code=422, detail="There isn't enough price history to analyze this stock yet.") from None
        result["symbol"] = ticker
        result["name"] = provider.display_name(ticker)
        result["model"] = _model_forecast(ticker, df, bench)
        _one_normal_odds(result)
        result["data_source"] = provider.license_note
        result["disclaimer"] = DISCLAIMER
        return result

    # A result built while the benchmark or VIX was down is served but not cached, so it heals on retry.
    return _analysis_cache.get_or_set(
        ticker, run, keep=lambda r: r["risk"].get("benchmark") is not None and r["model"]["status"] != "unavailable")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "provider": provider.name}


@app.get("/api/search")
async def search(q: str = Query(..., min_length=1, max_length=40)) -> Dict[str, Any]:
    try:
        # Cached, because the search box asks on every typing pause and Yahoo throttles frequent requests.
        hits = await run_in_threadpool(_search_cache.get_or_set, q.strip().lower(), partial(provider.search, q.strip(), 8))
    except ProviderError:
        log.exception("search failed for %r", q)
        raise HTTPException(status_code=502, detail="Search is unavailable right now. Please try again shortly.") from None
    # Prices are labelled in USD, so only US listings (no exchange suffix like VOD.L) are offered,
    # each ticker once: the page is per ticker, so a second row for it would open the same page.
    results: List[Dict[str, Any]] = []
    seen = set()
    for h in hits:
        symbol = h.symbol.upper()
        if TICKER_RE.match(symbol) and symbol not in seen:
            seen.add(symbol)
            results.append(h.to_dict())
    return {"results": results}


@app.get("/api/analyze/{ticker}")
async def analyze_ticker(ticker: str) -> Dict[str, Any]:
    t = _norm_ticker(ticker)
    return await run_in_threadpool(_analyze, t)


@app.get("/api/compare")
async def compare(tickers: str = Query(..., max_length=200)) -> Dict[str, Any]:
    syms: List[str] = []
    for raw in tickers.split(","):
        if raw.strip():
            t = _norm_ticker(raw)
            if t not in syms:
                syms.append(t)
    if not 2 <= len(syms) <= MAX_COMPARE:
        raise HTTPException(status_code=400, detail=f"Pick between 2 and {MAX_COMPARE} stocks to compare.")

    def run() -> Dict[str, Any]:
        closes = {}
        missing = []
        for s in syms:
            try:
                closes[s] = _history(s)["Close"]
            except HTTPException:
                missing.append(s)
        out = analysis.compare(closes) if len(closes) >= 2 else {"available": False, "symbols": list(closes)}
        out["missing"] = missing
        out["disclaimer"] = DISCLAIMER
        return out

    return await run_in_threadpool(run)


@app.get("/api/{rest:path}")
def api_not_found(rest: str) -> None:
    raise HTTPException(status_code=404, detail="Unknown API route.")


# --------------------------------------------------------------------------- #
# Built frontend (production)
# --------------------------------------------------------------------------- #

if (DIST / "index.html").is_file() and (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        candidate = (DIST / path).resolve()
        if path and candidate.is_file() and DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
