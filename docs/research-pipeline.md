# Research pipeline: next-day stock prediction

> Research code, not financial advice. Backtests are not a guarantee of future returns.

End-to-end, reproducible next-day price prediction for **META, NVDA, AMD, MSFT, QCOM** (and an `^GSPC` benchmark), with an offline browser dashboard. Training runs on the BYU supercomputer (Slurm, see [section 2b](#2b-training-on-the-supercomputer)); the dashboard and prediction server run locally.

---

## 1. Quick start (local: view results after a training run)

```bash
git pull                                    # fetch results/ + saved_models/ once a cluster run has committed them
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python server.py --open
```

This serves the trained results at <http://127.0.0.1:8080/dashboard.html> and a live prediction API ([section 3b](#3b-prediction-api)). Training itself runs on the cluster ([section 2b](#2b-training-on-the-supercomputer)).

---

## 2. Everyday commands

| Goal | Command |
| --- | --- |
| Download any missing price/FRED caches | `python fetch_data.py` |
| Re-download all prices and FRED data | `python fetch_data.py --refresh` |
| Run all 5 tickers + write report | `python run_experiment.py` |
| Run a single ticker (faster; see note below) | `python run_experiment.py --ticker NVDA` |
| List supported tickers | `python run_experiment.py --list-tickers` |
| Skip dashboard payload | `python run_experiment.py --skip-dashboard` |
| Skip report regeneration | `python run_experiment.py --skip-report` |
| Regenerate the report only | `python report.py` |
| Start the dashboard server | `python server.py` |
| Start & open the browser | `python server.py --open` |
| Use a different port | `python server.py --port 9000` |

`--ticker` runs overwrite `results/results_all.csv`, `results/charts_data.json`, and `report.md` with only the tickers in that run. Use them for quick checks, and do a full run before committing results.

### Deep-learning experiments

`dl_experiments.py` sweeps recurrent-model variants and appends one row per run to `results/dl_experiments.csv`, with per-epoch train/validation loss curves in `results/dl_curves/`.

| Command | Varies |
| --- | --- |
| `python dl_experiments.py --grid baseline --ticker NVDA` | The four `run_experiment.py` architectures |
| `python dl_experiments.py --grid cells` | RNN vs. GRU vs. LSTM |
| `python dl_experiments.py --grid size` | Layer count and width |
| `python dl_experiments.py --grid lookback` | Window length (5, 7, 21, 63 days) |
| `python dl_experiments.py --grid features` | Returns only vs. technical vs. all 35 features |
| `python dl_experiments.py --grid regularization` | Dropout, weight decay, learning rate |
| `python dl_experiments.py --grid all` | Everything above |

Omit `--ticker` to run all five tickers. Add new variants by editing `GRIDS` in the script. Compare `test_ret_rmse` against `test_zero_ret_rmse` (always predicting a 0% move), and check `test_frac_pred_up` and `test_corr`: a run that predicts "up" on ~100% of days with near-zero correlation has collapsed to the average return.

---

## 2b. Training on the supercomputer

These Slurm scripts were written for BYU's cluster, whose account ends about 2026-12-30. Without it, run the same commands locally: `.venv/bin/python run_experiment.py` and `.venv/bin/python dl_experiments.py --grid baseline` (they use Apple's GPU when present). On a cluster, compute nodes may have no internet, so every input (Yahoo prices and FRED macro data) is cached in `data/` and committed to the repo. Training uses exactly what is in `data/`; nothing is downloaded during a job.

**Refreshing data before a run.** `scripts/setup.sh` only downloads files that are missing, so it keeps the committed caches as they are. To extend the test window to the latest trading day, run `python fetch_data.py --refresh` (locally or on the login node), then commit and push `data/` before submitting the job.

```bash
# on the login node
git clone https://github.com/CHAOLIN99/market-forecasting-lab.git && cd market-forecasting-lab   # or: git pull
bash scripts/setup.sh                       # uv venv (Python 3.12) + requirements + any missing data caches

sbatch scripts/sbatch_train.sh              # full pipeline, all tickers, one A100 job
sbatch scripts/sbatch_dl_experiments.sh     # DL sweep; pass a grid name, e.g. ... sbatch_dl_experiments.sh lookback

squeue -u $USER                             # job status; logs in slurm_logs/
```

When the job finishes, commit and push `results/`, `saved_models/`, and `report.md` from the cluster, then `git pull` locally and run `python server.py --open` to view the dashboard.

Deep-learning models run on CUDA when available (then MPS, then CPU). On Python 3.12 the real XGBoost is used; the `HistGradientBoostingRegressor` stand-in only applies on Python 3.14+.

**After changing features** (anything in `data_pipeline.py`), retrain before using the prediction API: the saved scalers and models expect the feature set they were trained on.

---

## 3. Using the dashboard

Open `http://127.0.0.1:8080/dashboard.html`. The URL's hash decides the page, so everything is bookmarkable:

| Route | What it shows |
| --- | --- |
| `#/overview` | Cross-ticker best-model summary, RMSE bar chart, directional-accuracy heatmap |
| `#/ticker/NVDA` | Per-ticker price vs. predictions, equity curves, feature importance, regime timeline |
| `#/compare` | Small-multiples price charts (one per ticker) |
| `#/methodology` | System architecture + guarantees |

### Keyboard shortcuts

| Keys | Action |
| --- | --- |
| `g` then `o` / `t` / `c` / `m` | Jump to Overview / Ticker / Compare / Methodology |
| `←` / `→` / `Home` / `End` on ticker pills | Move between tickers |
| `Shift` + mouse wheel on a chart | Zoom the x-axis |
| Pinch / drag on trackpad | Pan/zoom the x-axis |
| `Enter` in a date input | Apply the date range |

### Controls in the header

- **Dark** toggle — remembered in `localStorage`; falls back to OS preference.
- **Regimes** toggle — overlays HMM regime bands on the price chart.
- **Date range** — filters all per-ticker charts. Non-trading dates snap to the nearest trading day automatically.
- **Export PNG** — downloads the current price or RMSE chart as PNG.
- **Reset zoom** — only visible after you've zoomed/panned.

### Loading a different dataset

Append a `data` query param: `dashboard.html?data=/results/other_charts_data.json`. The file must match the schema of [`results/charts_data.json`](../results/charts_data.json) and live under `results/`, because the server only serves `dashboard.html`, `css/`, `js/`, and `results/`.

---

## 3b. Prediction API

`python server.py` also exposes a JSON API for live next-day forecasts. The server binds to `127.0.0.1` by default and, when bound to loopback, rejects requests whose `Host` header isn't `localhost`/`127.0.0.1` (DNS-rebinding protection). It needs internet access, and `saved_models/` must come from a training run on the current feature set.

**What the forecast means:** the server downloads fresh daily prices and FRED macro data, rebuilds the 35 training features, and runs the saved Tier-3 models plus the stacking ensemble on the latest trading day. The headline number is the stacking ensemble. **BUY/SELL** (research output only; Candle Compass never shows these labels) appears only when it expects a move over 0.25% *and* at least 5 of 8 models agree (at most 3 of 8 for SELL); otherwise **HOLD**. Backtest hit-rate and regime come from the last `run_experiment.py` run. Only the five trained tickers are covered; others return "not covered". This is educational output, not financial advice.

**API:**

| Route | Returns |
| --- | --- |
| `GET /api/health` | `{"ok": true}` |
| `GET /api/tickers` | Covered tickers |
| `GET /api/predict/<TICKER>` | Live forecast, per-model forecasts, backtest stats |

Prices are cached for 15 minutes and macro data for 6 hours, so the first request for a ticker takes a few seconds and later ones are instant.

---

## 4. What gets produced

| Path | Purpose |
| --- | --- |
| `data/raw_<TICKER>.parquet` | Cached Yahoo Finance OHLCV (`raw__GSPC.parquet` is the S&P 500 benchmark) |
| `data/fred_raw.parquet` | Cached FRED macro series |
| `saved_models/` | Fitted scalers, Tier-3 models, and stacking meta-models (joblib) |
| `results/results_all.csv` | Long-form metrics, one row per (ticker × model) on the test window |
| `results/dl_experiments.csv`, `results/dl_curves/` | Deep-learning sweep results and per-epoch loss curves |
| `results/meta_<TICKER>.json` | Per-ticker pipeline metadata (hyperparams, runtime) |
| `results/charts/` | Static matplotlib charts (price, SHAP when available) |
| `results/charts_data.json` | **Dashboard payload** — the only file the frontend reads |
| `report.md` | Markdown report summarizing metrics and choices |

None of these are committed at the moment (see [Status](candle-compass.md#status-as-of-2026-12-06)); a full `run_experiment.py` run creates them.

---

## 5. Models

- **Baselines (Tier 0):** Naive (tomorrow = today's close), Buy & Hold, SMA 50/200 cross
- **Classical (Tier 1–2):** Holt–Winters, ARIMA on log returns
- Buy & Hold, SMA cross, Holt–Winters, ARIMA and the HMM forecast one price path from the end of training (never updated with test data). Each test day is scored against the next day's close using the path's forecast for that day (`evaluate.next_day_forecast`). They are multi-step forecasts, so they are not a like-for-like comparison with the one-step ML models.
- **Multivariate ML (Tier 3):** Ridge, MARS, RandomForest, SVR (fit on the most recent 2,000 rows), MLP, XGBoost, LightGBM. Each predicts the next-day log return from the 35 features below, with out-of-fold predictions from a 5-split `TimeSeriesSplit`. `pyearth` doesn't install on Python 3.12, so **MARS falls back to Ridge** and its results match Ridge's.
- **Deep learning (Tier 4):** RNN, LSTM-A, LSTM-B, BiLSTM (PyTorch; CUDA, then MPS, then CPU). Each predicts the next-day log return from a 7-day window of the same 35 scaled features as Tier 3, one step ahead from observed data. Early stopping uses the last 15% of the training period as a chronological validation set and restores the best weights.
- **HMM:** `GaussianHMM` regime labels + regime-conditional next-day forecast
- **Ensembles (Tier 5):** weighted voting (top-3 by OOF RMSE), stacking (Ridge meta-learner). Both are fit only on training rows that have real out-of-fold predictions; the first `TimeSeriesSplit` block never appears in a validation fold, so it is excluded (`ensemble_fit_rows` in `meta_<ticker>.json`)

### Features

35 inputs per trading day, built in `data_pipeline.py`, all scale-free (returns, ratios, or % of price) so that test-period values stay inside the training range even after large price moves. Raw prices, volume, and the CPI index level stay in the frame for targets and charts but are not model inputs. A `MinMaxScaler` is fit on the training period only.

| Group | Features |
| --- | --- |
| Day-t bar (known at the close) | `ret_0d`, `oc_ret` (open→close), `hl_range` (high/low), `vol_chg` |
| Lagged returns | `ret_1d`, `ret_5d`, `ret_21d` |
| Trend | `close_over_SMA_{10,20,50,200}`, `close_over_EMA_{12,26}`, `MACD_{line,signal,hist}_pct` |
| Momentum / volatility | `RSI_14`, `BB_width`, `ATR_14_pct`, `realized_vol_21`, `pct_52w_high`, `pct_52w_low` |
| Volume | `OBV_20d`, `vol_ratio`, `vol_z` |
| Calendar | `dow`, `month`, `is_month_end`, `is_quarter_end` |
| Macro (FRED) | `FEDFUNDS`, `T10Y2Y`, `VIXCLS`, `UNRATE`, `DGS10`, `CPIAUCSL_yoy` |

**No look-ahead:** rolling indicators are shifted one day. Monthly FRED series (fed funds, unemployment, CPI) are dated at the start of their reference month but published weeks later, so they are lagged 45 days to their approximate release date. Daily FRED series (VIX, 10-year yield, 10-year minus 2-year spread) appear on FRED the next business day, so each is used from the business day after its date.

### Targets and metrics

- **Regression target:** `y_reg = log(close[t+1] / close[t])`. Price forecasts are `close[t] · exp(prediction)`.
- **Primary metric:** test RMSE / mean price, with a 95% circular block bootstrap interval (200 resamples of 21-trading-day blocks, `config.BOOTSTRAP_BLOCK`, seed `config.RANDOM_SEED`). Daily errors cluster in time, so days are not resampled one by one.
- **Direction:** `dir_acc` is next-day sign agreement, skipping flat days. `cls_*` scores the same next-day forecast against `sign(close[t+1] − close[t])`: accuracy, precision, recall and F1 from its sign, AUC from the forecast return.
- **Benchmark:** `sharpe_bench` and `sharpe_vs_bench` use simple next-day S&P 500 returns, the same units and timing as the strategy's simple returns.
- **Missing data:** a day without a close is dropped, never filled. FRED values carry the last *published* value forward (causal); technical features are not forward-filled, so a row with a gap is dropped.
- **Trading:** long when the forecast is above today's close, 0.1% cost per position change; reports annualized return, Sharpe, max drawdown, Calmar, and Sharpe of excess returns over the S&P 500 on the same day.

### Train / test splits

- `NVDA / AMD / MSFT / QCOM`: train `2000-01-02` → `2024-12-31`
- `META`: train `2012-05-18` → `2024-12-31` (no pre-IPO padding)
- All: test `2025-01-01` → present

---

## 6. Troubleshooting

| Symptom | Fix |
| --- | --- |
| Dashboard shows `Dashboard data not found … HTTP 404` | Run `python run_experiment.py` to generate `results/charts_data.json`, then reload. |
| Browser caches an old version | The server sets `Cache-Control: no-store`, but a hard reload (`⌘⇧R`) forces it. |
| Port 8080 already in use | `python server.py --port 9000` (or set `PORT=9000`). |
| `XGBoost segfaulted` on Python 3.14 | On Python 3.14+ `models/classical.py` runs `HistGradientBoostingRegressor` under the `XGBoost` name. The class that actually ran is recorded under `estimators` in `results/meta_<TICKER>.json`; use Python 3.12 for real XGBoost. |
| Job fails with a network error on a compute node | Run `python fetch_data.py` on the login node so `data/` holds every price and FRED cache. |
| `/api/predict/...` returns `Feature mismatch: built N, scaler expects M` | `saved_models/` predates a feature change. Retrain (`sbatch scripts/sbatch_train.sh`) and pull the new models. |
| A file under `data/` or `saved_models/` returns 404 in the browser | Intentional — the server only serves `dashboard.html`, `css/`, `js/`, and `results/`. |
| Test window ends months ago | The cached prices are stale. Run `python fetch_data.py --refresh` and commit `data/`. |
| Regime overlay shows nothing | The ticker's `charts_data.json` must include `regime` + `regime_names`; an empty HMM run leaves them `null`. |

---

## 7. Project layout

```
.
├── config.py              # tickers, date ranges, hyperparam defaults
├── data_pipeline.py       # Yahoo download, FRED macro (release-lagged), 35 features, train/test split
├── fetch_data.py          # pre-download all inputs into data/ (for offline compute nodes)
├── run_experiment.py      # orchestrates training + evaluation + dashboard export
├── dl_experiments.py      # deep-learning experiment sweeps
├── scripts/               # setup.sh, Slurm job scripts (sbatch_*.sh), check.sh + check_diff.py (commit checks)
├── evaluate.py            # metric computation (RMSE/mean, dir acc, Sharpe, drawdown, R²)
├── report.py              # renders report.md from results/results_all.csv
├── server.py              # local server: dashboard files + /api/* prediction routes
├── predict_service.py     # live next-day forecasts from saved models
├── models/
│   ├── classical.py       # Ridge, MARS, RF, SVR, MLP, XGBoost, LightGBM
│   ├── deep_learning.py   # RNN / LSTM variants (PyTorch)
│   ├── ensemble.py        # voting + stacking
│   ├── hmm_regime.py      # Gaussian HMM regime model
│   └── timeseries.py      # Holt-Winters, ARIMA
├── dashboard.html         # dashboard shell (no build step)
├── css/                   # @layer base/components/utilities
├── js/
│   ├── utils.js           # pure helpers (format, clamp, debounce, raf-throttle)
│   ├── data-loader.js     # fetch + validate + one-time preprocess
│   ├── components.js      # DOM components (diff-updating)
│   ├── charts.js          # Chart.js wrappers (upsert-in-place)
│   └── app.js             # state, routing, render dispatch
├── data/                  # cached prices + FRED parquet (data/universe/ for the K-line model, not committed)
├── saved_models/          # scalers, Tier-3 and stacking models; kline/ holds the Candle Compass model
├── results/               # metrics + dashboard payload + static PNG charts
├── api/                   # Candle Compass FastAPI app (providers, chart analysis, routes)
├── kline_model/           # K-line up/down model: features, splits, model, honesty gate, training, ONNX inference
├── web/                   # Candle Compass React + Vite frontend (colours in web/src/palette.css)
├── render.yaml            # Render blueprint for the Candle Compass API
├── Dockerfile             # the Candle Compass API as a container (local runs, Docker hosts)
├── .github/workflows/     # ci.yml: checks, unit/API and browser tests; pages.yml: deploy + live smoke test
├── .githooks/pre-commit   # runs scripts/check.sh --staged
├── ruff.toml              # Python lint rules used by the checks
└── tests/                 # pytest suite for api/, kline_model/ and the research baselines/ensembles
```

---

## 8. Design notes (frontend)

The dashboard is intentionally a no-build vanilla JS app. Its colours come from `css/palette.css` (the same palette as Candle Compass). `css/styles.css` turns them into theme variables and per-series chart colours: `--model-*`, `--tier-*`, `--regime-*`, and `--acc-*` for the accuracy heatmap. Each model keeps its own line colour, drawn from palette families: sand and brown for baselines, sage tones for ML, terracotta for deep learning, ink for ensembles. A few muted companions (olive, slate-teal, dusty blue) tell neighbouring ML lines apart.

The dashboard is intentionally a no-build vanilla JS app. Smoothness comes from:

- **Scoped render dispatch** — `DIRTY.{DATA,ROUTE,TICKER,MODELS,DATE,REGIME,THEME}` flags are OR-ed into a single RAF-batched paint. Toggling a model never re-renders the whole page.
- **In-place chart updates** — `upsertChart` swaps `chart.data` / `chart.options` then calls `chart.update("none")` instead of `destroy()` + `new Chart()`.
- **Memoized slicing** — per-ticker date-range slices are cached in an LRU of 32; non-trading dates snap to the nearest trading day via a binary search on the dates array.
- **Lazy ticker sections** — only the initial ticker's DOM is built up front; others are cloned from a `<template>` on first visit.
- **Event-driven zoom reset** — no polling; the Chart.js zoom plugin's `onZoomComplete` / `onPanComplete` drive the Reset button's visibility.
- **CSS var cache** — invalidated on theme flip; chart colors are then re-derived without recreating charts.

The research dashboard has no database, no Node and no framework: results are static JSON, there's nothing to persist, and the component tree is small enough that a framework would add cost without paying it back. (The separate Candle Compass site in `web/` uses React by choice.)

