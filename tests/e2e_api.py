"""
The Candle Compass API with synthetic prices, for the Playwright browser tests (web/e2e/).
Never deploy this: it serves made-up prices.

    .venv/bin/python -m tests.e2e_api        # listens on 127.0.0.1:$E2E_API_PORT (default 8765)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import uvicorn

from api import main
from tests.fixtures import SyntheticProvider

main.provider = SyntheticProvider()
# No real model dir: browser tests must not load the committed ONNX or call FRED.
os.environ["KLINE_MODEL_DIR"] = str(Path(__file__).resolve().parent / "no_model")

# e2e_api historically returned not_deployed for every ticker. A schema-faithful stub lets
# Playwright assert the normal-odds test_check line without inventing a different response shape.
_COVERED = {"AAPL", "KO", "SPY"}


def _stub_horizon(normal: float, days: int) -> Dict[str, Any]:
    return {
        "days": days,
        "prob_up": None,
        "prob_down": None,
        "normal_odds": normal,
        "tested": True,
        "passed": False,
        "checks": {
            "beats_normal_brier": False,
            "beats_normal_log_loss": False,
            "calibrated": False,
            "robust_across_months": False,
        },
        "range": {"p10": -0.1, "p50": 0.02, "p90": 0.12},
        "range_passed": True,
        "test": {
            "windows": 5000,
            "brier_model": 0.25,
            "brier_normal": 0.24,
            "ece": 0.05,
            "normal_ece": 0.043,
            "accuracy": 0.52,
            "normal_accuracy": 0.55,
            "win_share": 0.4,
            "reliability": [],
            "normal_reliability": [
                {"from": 0.5, "to": 0.55, "count": 2000, "avg_pred": 0.53, "actual_up": 0.54},
                {"from": 0.55, "to": 0.6, "count": 8000, "avg_pred": 0.58, "actual_up": 0.55},
                {"from": 0.6, "to": 0.65, "count": 5000, "avg_pred": 0.61, "actual_up": 0.506},
                {"from": 0.65, "to": 1.0, "count": 69, "avg_pred": 0.66, "actual_up": 0.04},
            ],
            "range_coverage": 0.78,
        },
    }


def _stub_model_forecast(ticker: str, df: pd.DataFrame, bench: Optional[pd.DataFrame]) -> Dict[str, Any]:
    del df, bench
    if ticker not in _COVERED:
        return {
            "status": "not_covered",
            "message": (
                "The model was trained and tested on a fixed list of large US stocks; "
                "this ticker is not on that list."
            ),
        }
    return {
        "status": "ok",
        "as_of": "2026-12-04",
        "horizons": {
            "1m": _stub_horizon(0.61, 21),
            "3m": _stub_horizon(0.62, 63),
        },
        "next_month_volatility": 0.22,
        "past_year_volatility": 0.2,
        "volatility_passed": True,
        "trained": {
            "created": "2026-12-06",
            "tickers": 500,
            "train_end": "2017-12-31",
            "val_end": "2021-12-31",
            "test_last_date": "2026-12-04",
            "normal_odds_pooled_as_of": "2026-12-04",
        },
    }


main._model_forecast = _stub_model_forecast


if __name__ == "__main__":
    uvicorn.run(main.app, host="127.0.0.1", port=int(os.environ.get("E2E_API_PORT", "8765")))