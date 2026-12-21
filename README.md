# Candle Compass

> **Educational project, not financial advice.** Everything here describes the past. Nothing in this repository tells anyone to buy or sell.

**Most stock-prediction demos show confident odds that are no better than a coin flip.
This one shows odds only after they pass an honesty test on data the model has never seen.**

**▶ Live: <https://chaolin99.github.io/market-forecasting-lab/>**

![Candle Compass home page](docs/img/candle-compass.jpg)

## The honesty gate

A model's up/down odds reach the page only if, on the 2022+ test period, they:

1. are calibrated (expected calibration error ≤ 0.03),
2. beat the "normal odds" (a blend of the stock's own 10-year rate and the pooled rate) on both Brier score and log loss, and
3. win at least 97.5% of month-block bootstrap resamples.

**The current model failed.** Validation picked epoch 0, so its odds equal the normal odds, and test AUC was
0.47 / 0.48 on the 1- and 3-month horizons. The site shows the normal odds and says why.
The likely-range and volatility forecasts passed and are shown. Numbers and method:
[`saved_models/kline/report.md`](saved_models/kline/report.md), [docs/candle-compass.md](docs/candle-compass.md#status-as-of-2026-12-06).

## What's in the repo

| Part | What it is |
|---|---|
| **Candle Compass** ([docs](docs/candle-compass.md)) | FastAPI backend and TypeScript site for people new to investing: price history, volatility, likely range, and gated up/down odds for 500 US stocks and ETFs |
| **Research pipeline** ([docs](docs/research-pipeline.md)) | Next-day return forecasts for META, NVDA, AMD, MSFT and QCOM with classical, time-series and deep-learning models, an ensemble, and an offline dashboard |

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt -r api/requirements.txt -c constraints.txt
.venv/bin/python -m pytest tests -q                 # tests
.venv/bin/uvicorn api.main:app --port 8000          # Candle Compass API
cd web && npm ci && npm run dev                     # Candle Compass site on :5173
```

Research pipeline commands, cluster training and the dashboard: [docs/research-pipeline.md](docs/research-pipeline.md).

## Docs

| Doc | What |
|---|---|
| [docs/candle-compass.md](docs/candle-compass.md) | Status, what the site shows, running and hosting it, API, the up/down model |
| [docs/research-pipeline.md](docs/research-pipeline.md) | Research pipeline: commands, dashboard, prediction API, models, features, splits |
| [docs/kline_data_plan.md](docs/kline_data_plan.md) | Data plan and gate design for the K-line model |
| [docs/decisions.md](docs/decisions.md) | Owner-approved decisions and known gaps |
| [AGENTS.md](AGENTS.md) | Rules for coding agents working in this repo |

## License

Code: [MIT](LICENSE). Price data comes from Yahoo Finance via yfinance and is not covered by this license; see "Data licensing" in [docs/candle-compass.md](docs/candle-compass.md).
