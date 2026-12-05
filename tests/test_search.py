"""Search offers each US ticker once: Tiingo returns one row per country listing (AAPL in the US
and in Canada) plus delisted symbols, and the site's prices are US listings in USD."""

import httpx
from fastapi.testclient import TestClient

from api import main
from api.providers import SearchHit, TiingoProvider

# Shaped like rows from Tiingo's /tiingo/utilities/search.
TIINGO_ROWS = [
    {"ticker": "AAPL", "name": "Apple Inc", "assetType": "Stock", "countryCode": "CA", "isActive": True},
    {"ticker": "AAPL", "name": "Apple Inc", "assetType": "Stock", "countryCode": "US", "isActive": True},
    {"ticker": "aapl", "name": "Apple Inc", "assetType": "Stock", "countryCode": "US", "isActive": True},
    {"ticker": "APPLX", "name": "Apple Old Corp", "assetType": "Stock", "countryCode": "US", "isActive": False},
    {"ticker": "APLMF", "name": "Apple Mutual Fund", "assetType": "Mutual Fund", "countryCode": "US", "isActive": True},
    {"ticker": "SPY", "name": "SPDR S&P 500 ETF", "assetType": "ETF", "countryCode": "US", "isActive": True},
]


def test_tiingo_search_keeps_active_us_listings_once():
    asked = {}

    def handler(request: httpx.Request) -> httpx.Response:
        asked["limit"] = request.url.params["limit"]
        return httpx.Response(200, json=TIINGO_ROWS)

    p = TiingoProvider("test-key")
    p._client = httpx.Client(transport=httpx.MockTransport(handler))
    hits = p.search("apple", limit=8)

    assert [(h.symbol, h.kind) for h in hits] == [("AAPL", "EQUITY"), ("SPY", "ETF")]
    assert asked["limit"] == "24"  # over-fetch so filtering still leaves up to 8 results


def test_tiingo_search_respects_limit():
    rows = [{"ticker": f"T{i}", "name": "x", "assetType": "Stock", "countryCode": "US", "isActive": True} for i in range(10)]
    p = TiingoProvider("test-key")
    p._client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=rows)))
    assert len(p.search("t", limit=3)) == 3


def test_search_route_drops_repeated_and_foreign_tickers(monkeypatch):
    class Stub:
        name = "stub"
        license_note = "Synthetic data."

        def search(self, q, limit=8):
            return [
                SearchHit("AAPL", "Apple Inc", "NASDAQ", "EQUITY"),
                SearchHit("aapl", "Apple Inc", "NYSE", "EQUITY"),
                SearchHit("VOD.L", "Vodafone", "LSE", "EQUITY"),
                SearchHit("MSFT", "Microsoft", "NASDAQ", "EQUITY"),
            ]

    monkeypatch.setattr(main, "provider", Stub())
    monkeypatch.setattr(main, "RATE", 1000)
    r = TestClient(main.app).get("/api/search", params={"q": "a"})
    assert r.status_code == 200
    assert [x["symbol"] for x in r.json()["results"]] == ["AAPL", "MSFT"]
