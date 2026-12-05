"""
The Candle Compass API with synthetic prices, for the Playwright browser tests (web/e2e/).
Never deploy this: it serves made-up prices.

    .venv/bin/python -m tests.e2e_api        # listens on 127.0.0.1:$E2E_API_PORT (default 8765)
"""

import os

import uvicorn

from api import main
from tests.fixtures import SyntheticProvider

main.provider = SyntheticProvider()

if __name__ == "__main__":
    uvicorn.run(main.app, host="127.0.0.1", port=int(os.environ.get("E2E_API_PORT", "8765")))
