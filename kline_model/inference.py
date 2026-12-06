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

from kline_model import evaluate as E
from kline_model import features as F
from kline_model.bootstrap import NORMAL_CLIP

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "saved_models" / "kline"
# Training reads each daily FRED series one trading day back and WTI oil five (features.CONTEXT_LAG),
# so it never saw a value older than that plus a holiday or a late release. Beyond these ages the last
# value carried forward would describe an older market than the model was trained on.
MAX_CONTEXT_AGE = {name: pd.Timedelta(days=12 if F.CONTEXT_LAG.get(name, 1) > 1 else 7) for name in F.MODEL_CONTEXT}
# The pooled rate blended into the normal odds is stored at training. Past this age it describes an
# older market than the forecast day, so the model is not run until it is retrained.
MAX_POOLED_AGE = pd.Timedelta(days=365)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _range_bands_ok(bands: Any) -> bool:
    """calibration[h]["range"] is four log-sigma edges and five lower and upper scales, all finite."""
    if not isinstance(bands, dict):
        return False
    edges, lower, upper = bands.get("sigma_edges"), bands.get("lower"), bands.get("upper")
    if not (isinstance(edges, list) and isinstance(lower, list) and isinstance(upper, list)):
        return False
    if (len(edges), len(lower), len(upper)) != (4, 5, 5):
        return False
    try:
        return all(math.isfinite(float(v)) for v in (*edges, *lower, *upper))
    except (TypeError, ValueError):
        return False


class Forecaster:
    """
    Runs the model only for the served tickers it was trained and tested on (meta["data"]["served"]):
    its test results say nothing about small caps, leveraged ETFs, the training-only bond and
    commodity funds, or other tickers outside that list. The "beats the S&P 500" output is not
    served until it is rebuilt with delisted tickers (docs/kline_data_plan.md, decision 9).
    """

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort

        self.dir = model_dir
        self.meta: Dict[str, Any] = json.loads((model_dir / "meta.json").read_text())
        spec = {"feature_version": F.FEATURE_VERSION, "channels": F.CHANNELS, "scalars": F.SCALARS,
                "lookback": F.LOOKBACK, "month_channels": F.MONTH_CHANNELS, "month_lookback": F.MONTH_LOOKBACK,
                "month_days": F.MONTH_DAYS, "horizons": F.HORIZONS}
        if any(self.meta.get(k) != v for k, v in spec.items()):
            raise RuntimeError("model was trained on a different feature set; retrain it")
        ev = self.meta["evaluation"]
        for key in F.HORIZONS:
            cal = ev["calibration"][key]
            if not math.isfinite(float(cal["adjustment_scale"])):
                raise RuntimeError(f"meta.json has no valid calibration for {key}; retrain it")
            if not _range_bands_ok(cal.get("range")):
                raise RuntimeError(f"meta.json has no valid range calibration for {key}; retrain it")
        no = self.meta["normal_odds"]
        self.shrink_w = np.array([float(no["weights"][k]) for k in F.RATES])
        self.pooled = np.array([float(no["latest"][k]) for k in F.RATES])
        self.pooled_as_of = pd.Timestamp(no["as_of"])
        if not (np.isfinite(self.shrink_w).all() and np.isfinite(self.pooled).all()):
            raise RuntimeError("meta.json has no valid normal-odds blend; retrain it")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.lock = threading.Lock()
        self.tickers = frozenset(t.upper() for t in self.meta["data"]["served"])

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

    def forecast(self, df: pd.DataFrame, market: pd.DataFrame, context: Dict[str, pd.Series]) -> Dict[str, Any]:
        """context: the MODEL_CONTEXT series from FRED, read exactly as in training (features.CONTEXT_LAG)."""
        # The stock and SPY are fetched and cached separately, so SPY can lag the stock by a day around
        # the close. The monthly view needs SPY's close on the forecast day, so forecast as of the last
        # day both have (as_of says which) rather than fill SPY.
        df = df[df.index <= market.index.max()]
        if len(df) <= F.MIN_HISTORY:  # the first usable sample is the day after MIN_HISTORY days
            years = F.MIN_HISTORY / F.TRADING_DAYS
            return {"status": "insufficient_history",
                    "message": f"The model needs about {years:.0f} years ({F.MIN_HISTORY} trading days) of history for this stock."}
        stale = [k for k in F.MODEL_CONTEXT
                 if k not in context or context[k].dropna().empty
                 or context[k].dropna().index.max() < df.index[-1] - MAX_CONTEXT_AGE[k]]
        if stale:
            return {"status": "unavailable",
                    "message": f"Market data the model needs is out of date ({', '.join(stale)}), so no model odds are shown."}
        if df.index[-1] - self.pooled_as_of > MAX_POOLED_AGE:
            return {"status": "unavailable",
                    "message": f"The model's average for the stocks it covers dates from {self.pooled_as_of.date()}, "
                               "over a year ago, so no model odds are shown until it is retrained."}
        f = F.build_features(df, market, context)
        t = len(df) - 1
        if not f.valid[t]:
            return {"status": "unavailable",
                    "message": "Some of the model's inputs are missing for this stock's latest day "
                               "(for example an S&P 500 price), so no model odds are shown."}
        x, m, own = F.window(f, t)
        # the same blend training applied: own 10-year rate with the pooled rate stored at training
        s = own.copy()
        s[F.RATE_COLS] = (F.shrink(own[F.RATE_COLS].astype(float) + 0.5, self.pooled, self.shrink_w) - 0.5).astype(np.float32)
        with self.lock:
            up_logit, _beat_logit, quant, logvol = self.session.run(None, {"x": x[None], "m": m[None], "s": s[None]})
        ev = self.meta["evaluation"]
        sigma_d = float(f.sigma[t])
        horizons: Dict[str, Any] = {}
        for j, (key, h) in enumerate(F.HORIZONS.items()):
            res = ev["horizons"].get(key, {})
            cal = ev["calibration"][key]
            normal = float(s[1 + j] + 0.5)
            prior = _logit(min(max(normal, NORMAL_CLIP), 1 - NORMAL_CLIP))
            a = float(cal["adjustment_scale"])
            p_up = _sigmoid(prior + a * (float(up_logit[0, j]) - prior))
            lo, mid, hi = (float(v) for v in quant[0, j])
            lo, hi = (float(v) for v in E.apply_range_bands(lo, mid, hi, float(s[0]), cal["range"]))
            scale = sigma_d * math.sqrt(h)
            p10, p50, p90 = (round(math.expm1(z * scale), 4) for z in (lo, mid, hi))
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
                "range": {"p10": p10, "p50": p50, "p90": p90},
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
                "normal_odds_pooled_as_of": self.meta["normal_odds"]["as_of"],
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
        "normal_ece": round(n["ece"], 4),
        "accuracy": round(m["accuracy"], 4),
        "normal_accuracy": round(n["accuracy"], 4),
        "win_share": round(b["win_share"], 3),
        "reliability": res["reliability"],
        "normal_reliability": res["normal_reliability"],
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
