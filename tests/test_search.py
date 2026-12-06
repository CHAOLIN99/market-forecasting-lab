"""Search offers each US ticker once: the page is per ticker and its prices are US listings in USD."""

from fastapi.testclient import TestClient

from api import main
from api.providers import SearchHit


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
