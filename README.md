# Market Forecasting Lab

> **Educational project, not financial advice.** Everything here describes the past. Nothing in this repository tells anyone to buy or sell.

Two projects share this repository and one Python environment:

1. **[Candle Compass](docs/candle-compass.md)**: a website that shows people new to investing what a stock's price has done, how bumpy it has been, and calibrated up/down odds, each with an honest note on how far to trust it. **Live: <https://chaolin99.github.io/market-forecasting-lab/>**
2. **[Research pipeline](docs/research-pipeline.md)**: next-day return forecasts for five tech stocks with classical, time-series and deep-learning models, an ensemble, and an offline dashboard.

![Candle Compass home page](docs/img/candle-compass.jpg)

## The honest result

The served K-line model **failed its honesty gate** on both horizons (1 and 3 months): validation picked epoch 0, so its up/down odds equal the "normal odds" (a blend of the stock's own 10-year rate and the pooled rate) and cannot beat them on the 2022+ test period (test AUC 0.47 / 0.48). The site shows the normal odds and says why. The likely-range and volatility forecasts passed and are shown. Numbers and method: [`saved_models/kline/report.md`](saved_models/kline/report.md), [docs/candle-compass.md](docs/candle-compass.md#status-as-of-2026-12-06).

The gate is the point of the project: a model's odds reach the page only if they are calibrated (ECE ≤ 0.03), beat the base rate on Brier and log loss, and win at least 97.5% of month-block bootstrap resamples.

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
