# CLAUDE.md: market-forecasting-lab

This file is the engineering contract for AI coding agents in this repository. It is loaded into every session. Follow it before changing code, data, model training, generated results, or either frontend. Optimize for correctness, reproducibility, and inspectability, not code volume, model complexity, or attractive charts.

Source: the project's AI agent engineering rules, adapted to the current repository (which now also contains the Candle Compass app). When this file and the code disagree on a critical contract, stop and ask.

## Division of work: Claude plans and reviews, Cursor executes (owner decision 2026-12-06)

To save Claude tokens, Claude only plans, reviews and suggests. The Cursor agent does all execution. This rule overrides every other place in this file that tells the agent to run, build, test, train or verify something.

- **Claude does:** read code and docs; diagnose; design the change; write a handoff brief for Cursor; review the diff, test output and reports that Cursor produces; and say what to fix. Claude may edit docs and plans (`CLAUDE.md`, `README.md`, `docs/`) when the owner asks.
- **Claude does not:** write or change code, run tests or checks (`pytest`, `scripts/check.sh`, `tsc`, `eslint`, `vite build`, Playwright), start servers, train, run scripts or notebooks, or watch CI. It does not spawn subagents to do these things either.
- **Handoff brief:** for every change, Claude writes one brief that the owner pastes into Cursor. It names:
  - the goal and why;
  - the files and functions to change, and the exact behavior wanted;
  - the rules from this file that apply (leakage, no test-period tuning, one PR per fix, no `--no-verify`);
  - the commands to run and their expected results;
  - what to report back (diff, command output, numbers from `report.md`/`meta.json`).
- **Review:** when Cursor's results come back, Claude checks them against the brief and sections 4–14. It writes a short list of fixes or approves the change. Approval comes only after Claude has seen the actual output; it never takes Cursor's word that something passed.
- The Cursor agent follows every rule in this file the same way Claude would. That includes the commit checks, one PR per fix, and stopping for approval (section 17).

## 0. What is in this repository

Two products share one repository and one Python environment:

1. **Research pipeline** (original): reproducible next-day log-return prediction for a few tickers, model evaluation, Markdown report, and a local no-build dashboard (`dashboard.html`) served by `server.py`. Training runs on the BYU supercomputer via Slurm.
2. **Candle Compass** (new): a public, beginner-friendly website. The user picks stocks; the site shows the K-line (candlestick) chart, plain-English readings, risk, "what happened after similar charts" odds with a walk-forward track record, and the K-line model's up/down probabilities (up + down = 100%).

### Candle Compass design decisions (user-approved; do not undo silently)

- Audience: people new to investing. Output is probabilities, ranges and track records, never BUY/SELL signals or personalized advice.
- "Accurate" means **calibrated**: when the site says 60%, about 60% of such cases went up in the untouched test period.
- Outcome is binary up vs down per horizon: 1 month (21 days) and 3 months (63); 1 week was dropped in v3. v3 adds a "beats the S&P 500" outcome, gated the same way but not served until rebuilt with delisted tickers (plan decision 9).
- Every number is compared with the stock's **normal odds** (its own rolling base rate of being up over the last ~10 years, using only outcomes already known). For the K-line model the normal odds are blended with the pooled rate of the served tickers, `w` fitted on validation per rate; serving uses the pooled rate stored at training and shows its date (plan decision 10).
- **Honesty gate** (`kline_model/evaluate.py`), per horizon on the test period: Brier and log loss below the normal odds, ECE <= 0.03, and >= 97.5% win share in a circular month-block bootstrap with blocks of 3/6 months for 1m/3m, computed on served tickers only. The likely range needs 74-86% walk-forward coverage on 2022+ (widths refit each January on outcomes already known); the volatility forecast must beat both "same as last year" and the served tickers' training-median constant by 5%, with >= 97.5% win share against each in 3-month-block resamples. Failing horizons show the normal odds plus the reason.
- Calibration is anchored on the normal odds with no free intercept: `p = sigmoid(prior + a*(z - prior))`, `a` in [0, 3] fitted on validation only. The likely range uses a lower scale and an upper scale in each of five volatility groups (`fit_range_bands`). Those widths are walk-forward (approved 2026-12-06): each January they are refit on served rows dated 2018-01-01 or later whose 63-day outcome is already known, and the site serves the fit on every such row.
- Splits: train <= 2017-12-31, validation 2018-2021, test 2022+; a sample belongs to a split only if its 63-day outcome is known inside it. Validation picks the epoch; epoch 0 (the normal odds) is a valid winner.
- Similar-chart (analog) odds lead the odds card only if their 3-year walk-forward track record has a lower Brier score than the normal odds and a month-block bootstrap win share >= 97.5% (`kline_model/bootstrap.py`, same blocks as the gate). Otherwise the normal odds lead and the analog odds are shown smaller as not reliable (approved 2026-12-05).
- Model odds only for served tickers the model was trained and tested on (`meta.json` -> `data.served`; universe.txt `train-only` funds are trained on but not served); others get status `not_covered`.
- Features are scale-free and causal (`kline_model/features.py`, `FEATURE_VERSION`). FRED series (VIX, oil, Treasury yields) enter with a one-day lag because FRED publishes late; WTI oil, which runs further behind, with five (`features.CONTEXT_LAG`). The kept screen inputs are `features.SCREENED`. Changing anything in `features.py` requires bumping `FEATURE_VERSION` and retraining; inference refuses mismatched models.
- The web server runs the model with onnxruntime only (no torch). The export is checked against PyTorch on all three outputs.
- Weak results are reported as weak. A smoke run where every horizon fails the gate is a valid, honest outcome.

### Commands

```bash
.venv/bin/python -m pytest tests -q                    # API + model tests
.venv/bin/uvicorn api.main:app --port 8000             # API (dev)
cd web && npm run dev                                  # frontend on :5173
cd web && npx tsc -b && npx eslint . && npx vite build # frontend checks
cd web && npx playwright test                          # browser tests (after vite build; starts tests/e2e_api.py)
scripts/check.sh --staged                              # every commit check (pre-commit hook: git config core.hooksPath .githooks)
python -m kline_model.data                             # cache universe prices + VIX (needs internet; login node)
python -m kline_model.screen --out results/kline_screen  # screen candidate inputs on train/validation only (CPU, no test data)
python -m kline_model.train --limit 40 --epochs 3 --epoch-samples 60000 --out <scratch dir>  # smoke run; never overwrite saved_models/kline
sbatch scripts/sbatch_kline_sweep.sh                   # settings sweep on 40 tickers, validation only (array job)
python -m kline_model.sweep results/kline_sweep        # rank the sweep settings
sbatch scripts/sbatch_kline.sh                         # full training on the cluster (add the sweep's winning flags)
```

Environment: `KLINE_MODEL_DIR`, `ALLOWED_ORIGINS`, `RATE_LIMIT_PER_MIN`, `TRUST_PROXY` (see README).

### Known gaps (as of 2026-12-06)

- The served K-line model is committed: `saved_models/kline/` (model.onnx, meta.json, report.md; `check_diff.py` lets only `saved_models/kline/model.onnx` through and still refuses `.pt`). Render builds the API from the repository, so a new model reaches the site by committing these three files. The research dashboard has no `results/charts_data.json` until `run_experiment.py` runs.
- The first full K-line run (2026-12-05, 181 tickers; commit `3b2b0c7`) failed the up/down gate on every horizon; validation picked epoch 0. Range and volatility passed. On 2022+ the normal odds were themselves miscalibrated for 1m/3m (ECE 0.053/0.079).
- The v3 full run (2026-12-06, BYU cluster, `--d-model 96` from the sweep; 506 tickers trained, 500 served) failed the up/down and beat gates on both horizons: validation picked epoch 0, so the served odds equal the normal odds. Test ECE of the normal odds 0.043 (1m) / 0.061 (3m), AUC 0.474 / 0.483. Range coverage 78.9% / 80.5% and the volatility forecast passed. The served network is a Mac retrain of the same settings and data (2026-12-06, 26 min on an M4, no BF16/GPU-resident data): identical up/down and beat numbers, volatility MAE 0.253 vs 0.283 / 0.279 with block win share 1.00 against each baseline. The served `meta.json` gives the likely range a lower scale and an upper scale in each volatility quintile, walk-forward (approved 2026-12-06): each January the widths are refit on served rows dated 2018-01-01 or later whose 63-day outcome is already known, and the site serves the fit on every such row known by 2026-12-04. The network weights were left as trained. Walk-forward coverage on 2022+ is 78.1% (1m) and 78.9% (3m) (`saved_models/kline/report.md`), inside 74–86%. By year, 1m is 76.5 / 78.6 / 81.3 / 78.9 / 74.6% and 3m is 77.5 / 76.3 / 82.1 / 77.9 / 81.2% (2022 through 2026). By volatility group the report lists each year; the highest-volatility group is under 74% in 2022, 2023, 2025 and 2026 for 1 month (69.1 / 69.5 / 72.5 / 72.2%) and in 2022, 2023 and 2025 for 3 months (70.0 / 66.8 / 67.9%). The gate checks the pooled coverage. All six sweep settings are in `results/kline_sweep/`; only `wide` beat the normal odds on validation (by 0.0012).
- The served model's pooled rate is dated 2026-12-04; after a year (`inference.MAX_POOLED_AGE`, about 2027-12-04) the site stops showing model odds and uses each stock's whole-history rate until the model is retrained with refreshed data (`python -m kline_model.data --refresh`).
- The BYU cluster account ends about 2026-12-30 and will not be renewed. The site needs no training to run (onnxruntime on CPU, live prices from Yahoo, FRED context) and serves the Mac-retrained model. Retraining runs on a Mac without `--bf16`/`--gpu-data` (README, "Training without the cluster"): the full run took 26 min and 6.4 GB on an M4. Any new training or methodology change needs the owner's go-ahead.
- Input screen of 2026-12-05 (plan section 7, `results/kline_screen/`): 6 of 44 placebos passed, so a test now counts only if its placebo fails. The model reads the kept inputs as scalars (`features.SCREENED`: mom_12_1, spy_trend, oil_12m lagged 5 trading days because FRED publishes it late, term_spread; VIX is the daily channel). Most are market-wide timing inputs judged on one 4-year validation path.
- The site is a personal, non-commercial project and serves Yahoo prices through yfinance (owner decision 2026-12-06; Yahoo's terms allow personal use and do not license redistribution, which the owner accepts). Live since 2026-12-05: GitHub Pages (`.github/workflows/pages.yml`, repo variable `API_BASE` = https://candle-compass-api.onrender.com) + Render free plan (`render.yaml`, yfinance provider; sleeps when idle, so the first request after a pause can take about a minute). The site pings `/api/health` once on load, and after 4 s of loading the stock and compare pages say the server may be waking up. Yahoo can throttle cloud servers; the API then returns 502 with a plain message. `Dockerfile` runs the API in a container for local use. Hugging Face Docker Spaces were rejected: they need a paid plan.
- The repo lives in OneDrive, which sometimes renames `web/dist/assets` to `assets 2` after a rebuild (local builds then serve no JavaScript) and `web/public` to `public 2` (git then shows the favicons as deleted; rename it back, never commit the deletions). CI builds are unaffected.
- The training universe is today's surviving large caps (survivorship bias); the gate result applies only to that universe. The Learn page says so in "What this site can't do", along with the weaker likely range for the most volatile stocks.
- The committed model was trained and gated on Yahoo prices (`data/universe/_manifest.json`), the source the site serves.
- The page shows one normal-odds figure (`api/main.py:_one_normal_odds`): the model's blend for covered stocks, else the whole-history rate. For covered stocks a display-only `test_check` (`api/main.py:_test_check_for`) sits under that figure: the test-period reliability bin it falls in and how often stocks went up there; bins with fewer than 1,000 windows are not quoted, and it never changes the served odds. The similar-chart track record still scores against the stock's own past rate at each date; its text says so.
- Research pipeline methodology fixed 2026-12-06 (owner-approved): daily FRED lag; simple benchmark returns in `sharpe_vs_bench`; no forward fill of prices or technical features; `cls_*` scored against the next-day direction the forecast predicts; RMSE interval from a 21-day circular block bootstrap. Research results and models saved before these changes are stale until `run_experiment.py` is rerun.

## 1. Non-negotiable principles

1. Understand the relevant implementation, callers, configuration, data schema, and tests before editing.
2. Preserve the architecture: the Python research/training pipeline with its no-build vanilla dashboard, and the separate Candle Compass app (`api/`, `kline_model/`, `web/`). Do not merge them or let one import the other's internals.
3. Never silently change methodology: targets, features, feature timing, date splits, leakage controls, metrics, trading assumptions, model selection, or ensemble construction.
4. Never fabricate metrics, data freshness, training completion, model performance, test results, or visual verification.
5. Prefer the smallest correct change. Avoid speculative abstractions, broad rewrites, unnecessary dependencies, and unrelated cleanup.
6. Make failures visible. Do not hide errors with broad exception handling, fake success states, or silent substitutions.
7. Treat this as an educational forecasting/research tool, not an automated financial adviser or trading system.

If a request conflicts with these rules, stop and explain the conflict.

## 2. Project architecture and ownership

The repository README describes a Python pipeline for data acquisition, feature engineering, model training, experiments, evaluation, reports, and a local prediction API. Training is intended for the BYU supercomputer using Slurm; local use centers on inspecting results and running the dashboard/API. Compute jobs should use cached inputs and must not unexpectedly require network access.

The research dashboard (`dashboard.html`, `js/`, `css/`) is intentionally no-build vanilla JavaScript. It reads `results/charts_data.json`; it must not independently recreate the Python modeling pipeline.

The Candle Compass site in `web/` is the one approved exception: the user explicitly asked for a React website, so `web/` uses React 19 + Vite + TypeScript with npm. That approval covers `web/` only. Do not add a build step, npm or a framework to the research dashboard, and do not add a database anywhere.

| Area | Responsibility |
|---|---|
| `config.py` | Paths, tickers, date boundaries, seeds, experiment defaults |
| `data_pipeline.py` | Data preparation, feature engineering, target construction, chronological splits |
| `fetch_data.py` | Download/refresh and cache source data |
| `run_experiment.py` | Main experiment orchestration |
| `dl_experiments.py` | Deep-learning experiment sweeps |
| `models/` | Classical, deep-learning, time-series, HMM, ensemble implementations |
| `evaluate.py` | Metrics and backtest calculations |
| `predict_service.py` | Live forecast construction from current inputs and saved artifacts |
| `server.py` | Local static-file server and JSON API |
| `report.py` | Generate Markdown report from results |
| `dashboard.html`, `js/`, `css/` | Browser presentation and interaction |
| `scripts/` | Environment setup and Slurm jobs |
| `data/` | Cached Yahoo Finance and FRED inputs |
| `saved_models/` | Trained models, scalers, and related artifacts |
| `results/` | Metrics, charts, metadata, dashboard payload |
| `api/` | Candle Compass FastAPI app: Yahoo price provider (yfinance), chart analysis, routes, rate limiting |
| `kline_model/` | Pooled K-line up/down model: features, dataset/splits, model, evaluation + honesty gate, training, ONNX inference |
| `web/` | Candle Compass React frontend (Vite dev server proxies `/api` to 127.0.0.1:8000) |
| `tests/` | pytest suite for `api/` and `kline_model/` (`.venv/bin/python -m pytest tests -q`); `fixtures.py` synthetic prices; `e2e_api.py` API for browser tests (synthetic prices; stubs a covered model for AAPL, KO and SPY) |
| `web/e2e/` | Playwright browser tests (`site.spec.ts` synthetic data, `live.spec.ts` deployed site) |
| `scripts/sbatch_kline.sh` | Slurm job for `python -m kline_model.train` |
| `scripts/sbatch_kline_sweep.sh` | Slurm array job: settings sweep with `--validate-only` (no test numbers) |

Treat current implementation and configuration as authoritative if documentation and code disagree. Check before assuming a documented behavior still exists.

The research pipeline's tickers live in `config.TICKERS` (META, NVDA, AMD, MSFT, QCOM; `^GSPC` benchmark). The K-line model's training universe lives in `kline_model/universe.txt`. Do not hardcode ticker lists anywhere else.

## 3. Python engineering rules

- Follow the Python version and dependency constraints declared by the repository and cluster setup. The README documents Python 3.12 for training; do not casually raise the minimum version.
- Use `pathlib.Path` and paths from `config.py` (research pipeline) or module-level `ROOT`-relative paths (`api/`, `kline_model/`); avoid current-working-directory assumptions.
- Keep functions focused, inputs/outputs explicit, and public/nontrivial interfaces typed where useful.
- Avoid hidden global state, import-time downloads, import-time training, and import-time filesystem mutation.
- Do not add dependencies for tasks that the standard library or existing packages handle clearly.
- Avoid broad `except Exception` handlers. Translate errors only at meaningful boundaries and preserve diagnostic context.
- Never silently replace invalid, missing, or non-finite values with plausible-looking values.
- Preserve deterministic behavior where possible. Use the configured seed and seed relevant libraries/devices.
- Make dataframe columns, ordering, dtypes, indexes, and date semantics explicit at module boundaries.
- Avoid accidental pandas index alignment, chained assignment, and ambiguous mutation.
- Check duplicate dates, missing columns, non-monotonic indexes, unexpected duplicate rows, NaN, and infinity where relevant.
- Avoid unnecessary dataframe copies, but never sacrifice correctness for micro-optimization.

## 4. Financial time-series correctness — highest risk

A model can execute successfully and still be invalid because of look-ahead bias, leakage, timestamp mistakes, or unfair evaluation. Treat time alignment as a critical correctness property.

### 4.1 Chronology and leakage

- Preserve chronological train/validation/test boundaries. Do not randomly shuffle time-series observations for ordinary evaluation.
- Preserve configured train end/test start unless the user explicitly approves a methodology change.
- Use time-aware validation such as the project's documented `TimeSeriesSplit`.
- Fit scalers, imputers, selectors, encoders, and all learned preprocessing on training data only—not the full dataset.
- Validation must follow its training interval. Test data must not influence hyperparameter selection, early stopping, feature selection, threshold selection, or model choice.
- Never use future prices, future returns, future macro releases, or information unavailable at the prediction timestamp.
- For every rolling indicator, join, resample, shift, or forward fill, specify which information is available at each timestamp. Verify with a small hand-checkable example.
- Do not use backward fill to populate historical predictors from future observations.
- Do not assume a macro observation was public on its reference date. Preserve the FRED release-lag logic (`data_pipeline.load_fred_features`): monthly series 45 days, daily series one business day (approved 2026-12-06). Changing it is a methodology change.
- Guard against leakage through global normalization, full-period statistics, target-derived features, post-test filtering, or preprocessing before the split.
- If a feature's availability is uncertain, exclude it until its timing is verified.

### 4.2 Targets and units

Candle Compass targets are binary up/down outcomes per horizon (`kline_model/features.py`). The research pipeline's documented regression target is next-day log return:

`y_reg = log(close[t+1] / close[t])`

The documented conversion to price is:

`predicted_close = close[t] * exp(predicted_log_return)`

Preserve the target definition and units. Never mix simple returns, log returns, percentage points, and raw price changes. Use variable names that make units clear.

For target changes, verify date alignment with a tiny manually calculated series, prediction/target timestamps, missing sessions, market holidays, and ticker-specific history. Update training, evaluation, inference, reports, and dashboard labels together. Invalidate and retrain incompatible artifacts.

### 4.3 Feature engineering

- Treat `data_pipeline.py` (research pipeline) and `kline_model/features.py` (Candle Compass) as the only sources of their training features; inference reuses them, never a copy.
- Preserve exact feature names, order, units, and construction expected by saved scalers/models.
- Keep raw prices, volume, macro levels, and chart-only columns out of model inputs unless explicitly approved.
- Preserve scale-free feature semantics where intended.
- Verify rolling windows, lagged returns, technical indicators, calendar variables, and macro joins.
- Handle warm-up NaNs intentionally. Do not fill them with arbitrary constants just to make a model fit.
- Adding, removing, renaming, reordering, or redefining a feature changes the model input contract. Update metadata and retrain dependent artifacts.
- Never make inference silently adapt to a feature mismatch by dropping, padding, or reordering columns.

### 4.4 Backtesting and trading metrics

- Keep naive and zero-return baselines visible where applicable.
- Preserve transaction-cost assumptions, position timing, and benchmark alignment.
- Do not trade at a close using information only available after that close unless the execution assumption explicitly permits it.
- Account for costs when positions change, not merely when a prediction is generated.
- Verify annualization, compounding, drawdown, benchmark dates, and risk-free-rate assumptions.
- Distinguish prediction accuracy from strategy profitability. Lower RMSE does not imply a profitable strategy.
- Do not cherry-pick tickers, date windows, metrics, or model variants.
- Report weak and negative results honestly.
- Never present historical backtest performance as a guarantee of future returns.

### 4.5 Statistical claims

- Preserve metric meaning and whether higher or lower is better.
- Report test window and sample count alongside metrics where practical.
- Keep bootstrap/confidence-interval procedures reproducible; document resampling unit and seed.
- Do not assume overlapping observations are independent without justification.
- Do not claim significance from a visual gap or a single metric.
- Do not compare models evaluated on different dates or target definitions as if controlled.
- Once the final test set is used for tuning, stop describing it as untouched.

## 5. Model-specific rules

### Classical and machine-learning models

- Keep training and inference preprocessing identical.
- Preserve chronological out-of-fold prediction construction for stacking and model selection.
- Do not fit a meta-model on in-sample base predictions when OOF predictions are required.
- Record parameters, feature schema, training window, library versions where practical, and seed.
- Make fallback behavior explicit. A substitute estimator is not the same model.
- Do not label a fallback as XGBoost, LightGBM, MARS, or another algorithm unless it actually is that estimator. Preserve existing documented fallback behavior only when transparent in metadata and reports.
- Do not add model families merely to increase model count; state the hypothesis and evaluation plan.

### PyTorch and deep learning

- Preserve CUDA/MPS/CPU support; never assume CUDA exists.
- Make tensor shapes, sequence lengths, dtypes, batch dimensions, and device placement explicit.
- Avoid unnecessary device-to-host copies in training loops.
- Keep validation chronological and separate from training targets.
- Early stopping monitors validation only, restores best weights when intended, and never uses test metrics.
- Record seeds and acknowledge that GPU kernels may not be bitwise deterministic.
- Save metadata for architecture, lookback, feature count/order, target definition, and preprocessing.
- Validate checkpoints before loading. Never silently initialize a random model when a checkpoint is missing or corrupt.

### HMM and regimes

- Treat regime labels as inferred states, not objectively known market categories.
- Check that regime fitting uses only data available at the relevant time.
- Do not use full-sample regime fitting for historical out-of-sample claims unless the evaluation explicitly accounts for it.
- Handle state-label permutation; state numbers have no stable meaning across independent fits.
- Validate convergence, covariance behavior, missing values, and degenerate states.
- If regime output is absent or invalid, report that honestly; do not fabricate labels.

### Ensembles

- Preserve separation between base training, OOF predictions, meta-model fitting, and final test evaluation.
- Ensure every meta-model input is generated without access to that row's target.
- Fixed-origin forecast paths (Buy & Hold, SMA, Holt-Winters, ARIMA, HMM) are indexed by the day whose close they forecast; align them to scored rows only with `evaluate.next_day_forecast`, never by filling.
- Rows without a real out-of-fold prediction (the first `TimeSeriesSplit` block is never validated) are NaN, never 0, and are excluded from voting weights and the stacking fit (`models/ensemble.oof_rows`).
- Verify components refer to the same ticker, date, target, and units.
- Make missing component predictions explicit. Record ensemble membership and weights.
- Report which models contributed to each ensemble output.

## 6. Saved artifacts and schema compatibility

Saved models and scalers encode assumptions about the training pipeline.

- Treat `saved_models/` as outputs of a specific feature schema and training configuration.
- Before inference, validate ticker, feature names/order/count, lookback, target definition, scaler compatibility, and model architecture.
- Preserve metadata for training window and pipeline version.
- If features or targets change, mark old artifacts incompatible and retrain. Do not truncate arrays or insert zeros to bypass mismatches.
- Write artifacts atomically where practical: save to a temporary path, validate, then replace.
- Never overwrite the only known-good artifact before a replacement is produced and checked.
- Do not commit accidental temporary files, checkpoints, caches, or logs.
- Do not load untrusted pickle/joblib files; deserialization can execute code. Load only trusted project-generated artifacts.
- If loading fails, return a clear error. Never return a plausible forecast from another ticker or stale model.

## 7. Data acquisition, caching, reproducibility

- Keep downloading separate from training. Compute jobs should use intended cached inputs and must not unexpectedly require network access.
- Do not refresh committed caches as a side effect of an ordinary experiment run.
- Preserve the distinction between downloading missing data and explicitly refreshing data.
- Record source, retrieval time, date range, ticker, and schema where practical.
- Check timezone, trading calendar, duplicate dates, missing sessions, adjusted/unadjusted prices, and corporate-action handling.
- Do not assume Yahoo Finance and FRED share calendars or publication timestamps.
- Make network failures explicit. Do not substitute empty frames, synthetic rows, or stale data without a visible warning and provenance.
- Before committing refreshed data, inspect diffs, date coverage, row counts, and schema.
- A seed alone does not guarantee reproducibility; data snapshots, dependency versions, device behavior, and code revision matter too.

## 8. Prediction API and server security

- `server.py` (research dashboard): preserve loopback binding by default and the Host-header/DNS-rebinding protection. Do not expose it on `0.0.0.0` without explicit approval and security review.
- `api/main.py` (Candle Compass) is approved for public deployment behind a proxy. Keep its protections: strict ticker regex (US listings only), per-IP rate limiting (`RATE_LIMIT_PER_MIN`; rightmost `X-Forwarded-For` only when `TRUST_PROXY=1`), security headers, generic error messages with details logged server-side, and the path-traversal check on the SPA fallback.
- The site serves Yahoo prices through yfinance as a personal, non-commercial project (owner decision 2026-12-06). A commercial service would need a provider whose plan licenses public display.
- Keep API response schemas predictable and documented.
- Validate ticker names and route parameters. Never use untrusted path fragments to construct filesystem paths.
- Validate external data before inference.
- Preserve/document cache TTL behavior; make stale data visible when relevant.
- Do not block request handling with long training jobs.
- Return appropriate HTTP status codes and safe error messages. Keep tracebacks, local paths, environment variables, and secrets out of public responses.
- Preserve the intentionally limited static-file allowlist. Never expose `data/`, `saved_models/`, arbitrary repository files, or secrets through static serving.
- Do not add brokerage integration, trade execution, or account connectivity without explicit approval and a separate security review.
- Make stale model/data status visible when it affects a prediction.

## 9. JavaScript dashboard rules

The research dashboard (`dashboard.html`, `js/`, `css/`) is intentionally no-build vanilla JavaScript. Preserve that design.

- Do not add React, Vue, Angular, Svelte, TypeScript compilation, npm, bundlers, or Node to the research dashboard unless explicitly approved.
- Preserve module boundaries: utility helpers, data loading/validation, DOM components, chart wrappers, and app state/render dispatch.
- Preserve dirty-flag/requestAnimationFrame batching unless measured evidence justifies a change.
- Update Chart.js instances in place where appropriate; do not destroy/recreate every chart for every interaction.
- Keep memoization and caches bounded. Avoid expensive preprocessing in repeated render paths.
- Avoid global mutable state when module state or explicit arguments suffice.
- Clean up event listeners and observers when components are removed/reinitialized.
- Prefer events/callbacks over polling.
- Keep URL hash routing and bookmarkable routes functional.
- Preserve keyboard navigation, date-range behavior, zoom/pan, reset controls, and accessible labels.
- Use `textContent` for untrusted text. Do not inject API/dataset values into `innerHTML` unless safely escaped and justified.
- Validate JSON before rendering. Malformed or incompatible payloads need a clear error state, not a blank page or fabricated values.
- Never create fake chart points, zero-fill missing metrics, or silently relabel unavailable results.
- Keep frontend calculations consistent with Python semantics. Prefer the canonical generated payload for model results rather than duplicating financial calculations in JS.
- Preserve direct static deployment through the local server.
- Colours come only from `css/palette.css` (a copy of `web/src/palette.css`; `tests/test_palette.py` keeps them equal) through the variables in `css/styles.css`. Chart series colours are the `--model-*`, `--tier-*` and `--regime-*` variables, not hex values in JS.

### Candle Compass frontend (`web/`)

- React + TypeScript, no extra UI frameworks or state libraries; add npm dependencies only with a stated reason.
- Never use `dangerouslySetInnerHTML` for API data.
- Show probabilities, ranges and track records. Never show BUY/SELL/HOLD labels or personalized advice: the audience is beginners and the site must not read as a financial adviser.
- Model odds appear only when the horizon passed its honesty gate (`passed`), only for tickers in the model's training list, and always next to the normal odds. A failed or untested horizon shows the normal odds and says why; never show the rejected model's percentage as a headline.
- Explain financial terms in plain English through `glossary.ts` / `<Term>`.
- Colours come only from `web/src/palette.css` (user-chosen sage #5D866C, sand #C2A68C, linen #E6D8C3, ivory #F5F5F0, plus documented derived shades). Use role variables in `styles.css`; no hard-coded colours elsewhere. Keep text at 4.5:1 contrast or better.
- Verify with `npx tsc -b && npx eslint . && npx vite build` in `web/`, plus a browser check of the stock, compare and learn routes.

### Chart correctness

- Label axes, units, ticker, date range, and metric clearly.
- Distinguish price, return, percentage, normalized values, and currency.
- Do not imply a forecast is an observed price.
- Keep dates chronological and chart labels aligned after filtering.
- Do not connect across missing data in a way that implies continuity unless intended.
- Make stale/missing payload timestamps visible.
- Ensure PNG export reflects the current chart and selected date range.

## 10. HTML and CSS rules

- Preserve semantic HTML, accessible names, keyboard behavior, visible focus, and the skip link.
- Use buttons and links rather than clickable `div` elements.
- Preserve responsive behavior and light/dark mode.
- Follow existing CSS variables, layers, and component naming.
- Avoid broad selectors and `!important` without a clear reason.
- Keep chart styles separated where the current structure does so.
- Check contrast, focus states, reduced-motion preferences, and narrow viewports.
- Do not remove accessibility features to simplify visual changes.

## 11. Shell and Slurm rules

- Preserve separation between login-node setup/data preparation (`scripts/setup.sh`, which also runs `python -m kline_model.data`) and compute-node training (`sbatch scripts/sbatch_train.sh`, `scripts/sbatch_dl_experiments.sh`, `scripts/sbatch_kline.sh`).
- Do not assume compute nodes have internet access.
- Do not hardcode personal usernames, absolute home directories, tokens, or machine-specific paths.
- Keep Slurm resource requests explicit; explain changes to GPU, CPU, memory, wall time, or partition assumptions.
- Quote shell variables and handle paths containing spaces.
- Use safe shell practices such as `set -euo pipefail` where compatible; do not mask failures with `|| true`.
- Fail with useful messages when caches, environments, or executables are missing.
- Do not launch expensive full sweeps as a verification step without approval.
- Preserve logs/job identifiers. Never claim a job succeeded without checking exit status and outputs.

## 12. Dependency discipline

- Do not add or upgrade dependencies without explaining why and checking compatibility with the documented Python/cluster environment.
- Keep `requirements.txt` and setup scripts consistent.
- Be careful upgrading PyTorch, NumPy, pandas, scikit-learn, statsmodels, XGBoost, LightGBM, and plotting libraries; versions can affect numerical behavior and artifact compatibility.
- Distinguish an unavailable optional package from a failed required dependency.
- Do not silently downgrade functionality while keeping the same model label.
- Do not add a frontend package manager or build step to the research dashboard (`web/` already has npm by approval; keep its dependency list small).
- Document meaningful dependency changes and regenerate artifacts when required.

## 13. AI coding-agent anti-slop rules

Prohibited behavior:

- Rewriting whole modules when a localized fix is sufficient.
- Adding abstractions, registries, generic frameworks, or configuration layers without a concrete need.
- Adding dependencies to avoid a few clear lines of code.
- Duplicating feature engineering between training and inference.
- Duplicating financial metric calculations in Python and JavaScript.
- Catching all exceptions and returning zeros, empty objects, `None`, or HOLD as if successful.
- Using random, synthetic, stale, or forward-filled data to make a pipeline complete.
- Removing failing tests, weakening assertions, widening tolerances, or skipping checks to get a green run.
- Generating tests solely from implementation and treating them as independent proof.
- Tuning thresholds or model choices on the final test window.
- Changing splits or targets to improve scores without disclosure.
- Reporting only the best ticker, period, or model variant.
- Calling a fallback estimator by the intended estimator's name without disclosure.
- Fabricating chart data, confidence intervals, prediction histories, or model metadata.
- Treating successful import, HTTP 200, or chart render as proof of forecast correctness.
- Claiming a model is accurate, profitable, or production-ready without a defined and independently verified basis.

### Writing style for code, comments and docs

- Comments explain *why* (a timing assumption, a leakage guard, a non-obvious constraint), never *what* the next line does. Delete a comment that restates the code.
- No changelog or narration in code: no "new", "now", "fixed", "updated", "added for X", "Step 1", or references to a conversation or ticket. History belongs in commit messages.
- No commented-out code, debug prints, `console.log`, unused imports, unused variables or parameters, or exports nothing uses. Delete them; git keeps the history.
- No decorative banners or repeated section headers in new code; keep the existing ones only where a long file already uses them.
- An empty or broad `except` must say what failed (`log.exception`, `warnings.warn`, or a recorded status). Silent `pass`/`continue` is not allowed. Catch the narrowest exception that the call can actually raise when it is known.
- Do not add `# noqa`, `eslint-disable`, `type: ignore` or `@ts-ignore` to hide a finding; fix it, or explain in the same line why the rule does not apply.
- Docs state only what the code or an artifact shows today. When a command, default, result or file layout changes, update `README.md` and the "Known gaps" list above in the same change. Quote numbers from `report.md`/`meta.json`, not from memory.
- Write the shortest clear version: no filler adjectives ("robust", "seamless", "comprehensive"), no marketing tone, no summary paragraph repeating the list above it.
- Tests assert behavior that matters and would fail if it broke. A test that only checks "it runs" needs a comment saying why that is enough.

### Before every commit

A commit records only code that is already clean. Nothing is committed "to clean up later".

1. **Clean the change.** Re-read `git diff --cached` line by line and delete what a reviewer would delete: redundant or duplicated code (reuse the existing helper instead), dead branches, unused parameters, wrappers that only forward a call, comments that restate the code or narrate history, and docs that no longer match the code.
2. **Match the repository.** Use the patterns already in the touched area (paths, logging, error types, naming, palette variables, `<Term>`); do not introduce a second way of doing something the repo already does one way.
3. **Review for bugs and security.** Check edge cases (empty or short data, NaN, missing benchmark, failed provider), time alignment and leakage, and the protections in section 8 (input validation, rate limits, generic errors, no secrets or paths in responses). Run `/code-review` on the change when it touches `api/`, `kline_model/`, model code or more than a few lines of logic, and fix what it confirms.
4. **Run the checks.** `scripts/check.sh --staged` runs automatically as the pre-commit hook (enable once per clone with `git config core.hooksPath .githooks`). It blocks:
   - from the added lines (`scripts/check_diff.py`): lint or type suppressions without a same-line reason, debug statements, TODO/FIXME, silent `except: pass/continue`, comments that narrate history ("now", "fixed", "updated", "Step 1"), commented-out code, secrets, and committed `.env`/key/model-artifact files;
   - `ruff check .` with `ruff.toml` (unused code, bug patterns, named lambdas, bandit security rules) and `pytest tests` when Python changes;
   - `tsc`, `eslint` and `vite build` when `web/` changes.
5. **Never bypass it.** No `git commit --no-verify`, no weakening `ruff.toml`, `check_diff.py` or a test to get a green run. A false positive is fixed in the checker with a test in `tests/test_check_diff.py`. CI (`.github/workflows/ci.yml`) runs the same script, the full pytest suite and the Playwright browser tests (`web/e2e/`) on every pull request and merge to `main`, so a skipped hook still cannot merge. A change to a page, route or API field updates `web/e2e/site.spec.ts` in the same commit.

A number shown in both the site and the API (a ratio, a rate, a share) is computed once in `api/` and sent; components display it, never recompute it.

A small, transparent implementation with independent checks is better than sophisticated code whose correctness cannot be established.

## 14. Required verification workflow

### Before editing

1. Inspect `git status` and preserve unrelated user changes.
2. Read the target file and its callers/callees.
3. Identify the relevant data, model, artifact, API, or browser contract.
4. Classify the change: bug fix, refactor, performance change, or methodology change.
5. State expected behavior and how it will be verified.

### Python verification

- Run syntax/import checks for changed modules.
- Test date alignment, feature values, target construction, metrics, and artifact compatibility.
- Use small deterministic fixtures with hand-computable expected outputs.
- Run a small ticker/sample smoke test only if it will not overwrite important results.
- Check for NaN/inf leakage, feature-order mismatch, and future-data contamination.
- Verify training and inference produce the same feature schema.
- For model changes, use controlled chronological evaluation; do not tune on the final test set.
- Do not run full training or expensive DL sweeps without approval if they consume significant cluster/GPU resources.

### Frontend verification

- Run the local server and inspect in a browser when available.
- Check overview, ticker detail, compare, and methodology routes.
- Check missing/malformed payload behavior.
- Check date filtering, non-trading date snapping, ticker switching, theme, regimes, zoom/pan/reset, keyboard shortcuts, and PNG export when affected.
- Inspect browser console and network errors.
- Verify chart updates do not create duplicate canvases, stale legends, or unnecessary full redraws.
- If browser automation is unavailable, state that visual behavior was not verified.

### API/security verification

- Verify health, ticker-list, and prediction routes.
- Test unsupported tickers and malformed requests.
- Verify loopback/Host-header protections remain intact.
- Verify static serving cannot expose data caches, saved models, or arbitrary files.
- Verify errors do not disclose secrets or internal paths.

### Results/artifacts

- Compare output schemas before and after.
- Confirm dashboard payload matches frontend expectations.
- Confirm report metrics match underlying results.
- Confirm metadata describes the model and feature schema actually used.
- Do not overwrite known-good outputs during smoke tests.
- Inspect `git diff` for accidental generated files, large data changes, and unrelated modifications.

If a check cannot be run, say exactly why. Never imply it passed.

## 15. Safe change procedure

For changes affecting features, targets, splits, preprocessing, model architecture, metrics, backtest assumptions, or saved artifacts:

1. Describe current behavior.
2. Describe the proposed change and reason.
3. Identify affected training, evaluation, inference, reporting, and dashboard components.
4. Determine whether existing models/scalers become incompatible.
5. Define a leakage-resistant validation plan before implementation.
6. Obtain approval for methodology changes or expensive retraining.
7. Implement the smallest coherent change.
8. Add tests that independently verify intended semantics.
9. Retrain/rebuild only when authorized and necessary.
10. Report exactly what changed and what remains unverified.

For ordinary UI or documentation changes, do not trigger full model retraining.

## 16. Required final report

Every completed task must end with:

### Changed
- Files changed and purpose.
- Behavior or architecture changes.

### Correctness considerations
- Relevant data alignment, leakage, model/schema compatibility, API security, or browser behavior.
- Methodology assumptions preserved or changed.

### Verification
- Exact commands/checks run and results, including failures.
- Whether browser/visual verification was performed.
- Whether a real training run was performed and its scope.

### Artifacts
- Whether `data/`, `saved_models/`, `results/`, reports, or charts changed.
- Whether retraining is required before using the prediction API.

### Limitations
- Unverified behavior, missing dependencies, unavailable cluster/GPU, stale data, or other limitations.

Never say “all tests pass” unless all relevant tests were run and passed. Never say “verified” when only code inspection was performed.

## 17. Stop and ask for approval

Stop when:

- A request changes target, features, feature timing, splits, validation, metric definitions, trading assumptions, or model selection.
- A change requires expensive cluster/GPU compute or a full experiment sweep.
- A change refreshes/replaces committed source caches or important model artifacts.
- A dependency or frontend framework changes deployment assumptions.
- A change exposes the local server beyond loopback or adds external access or financial account connectivity.
- Code and documentation disagree on a critical contract.
- Verification requires unavailable data, hardware, services, or browser access.
- The only way to pass a check is to weaken it or conceal a failure.

Explain the risk and the smallest approval or information needed to continue.

## 18. Default agent mindset

This repository is a research pipeline, not merely an application that displays predictions. Correct time alignment, honest evaluation, reproducibility, and artifact compatibility matter more than code volume or visual polish.

**Do not optimize for a better-looking forecast. Optimize for a forecast and evaluation process that can withstand independent scrutiny.**
