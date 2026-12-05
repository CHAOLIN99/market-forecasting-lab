"""
Serve the trained model (onnxruntime only; no torch needed in the web server).

The model directory (default saved_models/kline, override with KLINE_MODEL_DIR) holds model.onnx
and meta.json written by kline_model.train. Without it, forecast() reports "not_deployed".
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from kline_model import features as F

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "saved_models" / "kline"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class Forecaster:
    """
    Runs the model only for tickers it was trained and tested on (meta["data"]["tickers"]): its test
    results say nothing about small caps, leveraged ETFs or other stocks outside that list.
    """

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort

        self.dir = model_dir
        self.meta: Dict[str, Any] = json.loads((model_dir / "meta.json").read_text())
        if self.meta.get("feature_version") != F.FEATURE_VERSION or self.meta.get("channels") != F.CHANNELS:
            raise RuntimeError("model was trained on a different feature set; retrain it")
        ev = self.meta["evaluation"]
        for key in F.HORIZONS:
            cal = ev["calibration"][key]
            if not all(math.isfinite(float(cal[k])) for k in ("adjustment_scale", "range_scale")):
                raise RuntimeError(f"meta.json has no valid calibration for {key}; retrain it")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.lock = threading.Lock()
        self.tickers = frozenset(t.upper() for t in self.meta.get("data", {}).get("tickers", []))

    def covers(self, ticker: str) -> bool:
        return ticker.upper() in self.tickers

    def not_covered(self) -> Dict[str, Any]:
        return {
            "status": "not_covered",
            "message": (f"The model was trained and tested on {len(self.tickers)} large, long-listed US stocks and "
                        "funds. This one isn't among them, so its test results don't apply here and no model "
                        "odds are shown."),
            "tickers": len(self.tickers),
        }

    def forecast(self, df: pd.DataFrame, market: Optional[pd.DataFrame], vix: Optional[pd.Series]) -> Dict[str, Any]:
        f = F.build_features(df, market, vix)
        t = len(df) - 1
        if not f.valid[t]:
            return {"status": "insufficient_history",
                    "message": f"The model needs about {F.WARMUP} trading days of history for this stock."}
        x, s = F.window(f, t)
        with self.lock:
            up_logit, quant, logvol = self.session.run(None, {"x": x[None], "s": s[None]})
        ev = self.meta["evaluation"]
        sigma_d = float(f.sigma[t])
        horizons: Dict[str, Any] = {}
        for j, (key, h) in enumerate(F.HORIZONS.items()):
            res = ev["horizons"].get(key, {})
            cal = ev["calibration"][key]
            normal = float(s[1 + j] + 0.5)
            prior = _logit(min(max(normal, 0.02), 0.98))
            a = float(cal["adjustment_scale"])
            p_up = _sigmoid(prior + a * (float(up_logit[0, j]) - prior))
            k = float(cal["range_scale"])
            lo, mid, hi = (float(v) for v in quant[0, j])
            lo, hi = mid - k * (mid - lo), mid + k * (hi - mid)
            scale = sigma_d * math.sqrt(h)
            to_ret = lambda z: math.expm1(z * scale)  # noqa: E731
            gate = res.get("gate", {})
            tested = bool(res.get("available", False))
            passed = tested and bool(gate.get("passed", False))
            horizons[key] = {
                "days": h,
                # the model's own odds are published only where it passed its test
                "prob_up": round(p_up, 4) if passed else None,
                "prob_down": round(1 - p_up, 4) if passed else None,
                "normal_odds": round(normal, 4),
                "tested": tested,
                "passed": passed,
                "checks": gate.get("checks", {}),
                "range": {"p10": round(to_ret(lo), 4), "p50": round(to_ret(mid), 4), "p90": round(to_ret(hi), 4)},
                "range_passed": tested and bool(res.get("range_gate_passed", False)),
                "test": _test_summary(res),
            }
        vol = float(np.exp(logvol[0])) * sigma_d * math.sqrt(F.TRADING_DAYS)
        return {
            "status": "ok",
            "as_of": f.dates[t].strftime("%Y-%m-%d"),
            "horizons": horizons,
            "next_month_volatility": round(vol, 4),
            "past_year_volatility": round(sigma_d * math.sqrt(F.TRADING_DAYS), 4),
            # shown only if, on the test period, it clearly beat both "like the past year" and a constant
            "volatility_passed": bool(ev["volatility"].get("passed", False)),
            "trained": {
                "created": self.meta.get("created"),
                "tickers": self.meta["data"]["n_tickers"],
                "train_end": self.meta["data"]["train_end"],
                "val_end": self.meta["data"]["val_end"],
                "test_last_date": self.meta["data"]["test_last_date"],
            },
        }


def _test_summary(res: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not res.get("available"):
        return None
    m, n, b = res["model"], res["normal_odds"], res["bootstrap_vs_normal"]
    return {
        "windows": m["n"],
        "brier_model": round(m["brier"], 5),
        "brier_normal": round(n["brier"], 5),
        "ece": round(m["ece"], 4),
        "accuracy": round(m["accuracy"], 4),
        "normal_accuracy": round(n["accuracy"], 4),
        "win_share": round(b["win_share"], 3),
        "reliability": res["reliability"],
        "range_coverage": round(res["range_coverage_p10_p90"], 4),
    }


_instance: Optional[Forecaster] = None
_loaded = False
_load_lock = threading.Lock()


def get_forecaster() -> Optional[Forecaster]:
    """Load once; None when no model is deployed or it failed to load (the reason is logged)."""
    global _instance, _loaded
    with _load_lock:
        if not _loaded:
            _loaded = True
            d = Path(os.environ.get("KLINE_MODEL_DIR", DEFAULT_DIR))
            if (d / "model.onnx").exists() and (d / "meta.json").exists():
                try:
                    _instance = Forecaster(d)
                except Exception as exc:  # bad/old model files: run without the model, but say why
                    logging.getLogger(__name__).error("K-line model in %s failed to load: %s", d, exc)
        return _instance
