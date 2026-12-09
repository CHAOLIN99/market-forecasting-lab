# AGENTS.md: market-forecasting-lab

Instructions for coding agents (Claude Code reads this through the `CLAUDE.md` symlink). Budget: 200 lines, checked in CI. Only what the code does not tell you. Decisions with their history and the current known gaps are in [docs/decisions.md](docs/decisions.md): read it before touching model, data or site behaviour.

**Optimize for a forecast and evaluation process that survives independent scrutiny, not for a better-looking number.**

## Two products, one repo

1. **Research pipeline**: next-day log-return forecasts for `config.TICKERS` (META, NVDA, AMD, MSFT, QCOM; `^GSPC` benchmark). `data_pipeline.py` → `models/` → `evaluate.py` → `report.py`; no-build vanilla JS dashboard (`dashboard.html`, `js/`, `css/`) served by `server.py`; training via Slurm (`scripts/sbatch_*.sh`).
2. **Candle Compass**: public beginner site. FastAPI `api/` (yfinance prices, analysis, rate limits) + pooled K-line model `kline_model/` (ONNX at serve time, no torch) + React 19/Vite/TS `web/`. Universe in `kline_model/universe.txt`.

Do not let one import the other's internals. Do not hardcode ticker lists elsewhere. Do not add a build step, npm or a framework to the research dashboard, or a database anywhere.

## Commands

```bash
.venv/bin/python -m pytest tests -q                     # API + model tests
.venv/bin/uvicorn api.main:app --port 8000              # API (dev)
cd web && npm run dev                                   # site on :5173, proxies /api
cd web && npx tsc -b && npx eslint . && npx vite build  # frontend checks
cd web && npx playwright test                           # browser tests (after vite build; starts tests/e2e_api.py)
scripts/check.sh --staged                               # pre-commit gate (git config core.hooksPath .githooks)
python -m kline_model.data                              # cache prices + VIX (internet; login node only)
python -m kline_model.train --limit 40 --epochs 3 --epoch-samples 60000 --out <scratch>  # smoke run; never into saved_models/kline
```

Environment: `KLINE_MODEL_DIR`, `ALLOWED_ORIGINS`, `RATE_LIMIT_PER_MIN`, `TRUST_PROXY` (docs/candle-compass.md). CI (`ci.yml`) runs `scripts/check.sh --base`, the full pytest suite and Playwright on every PR; a skipped hook still cannot merge.

## Time-series correctness (highest risk)

- Splits are chronological. Candle Compass: train ≤ 2017-12-31, validation 2018–2021, test 2022+; a sample belongs to a split only if its 63-day outcome is known inside it. Never shuffle, never tune anything (epochs, thresholds, features, model choice) on test.
- Fit every scaler, imputer and selector on train only. No backward fill of predictors; no forward fill of prices or technical features.
- FRED release lag (`data_pipeline.load_fred_features`, `kline_model/features.CONTEXT_LAG`): monthly series 45 days, daily series 1 business day, WTI oil 5. Changing a lag is a methodology change.
- Research target: `y = log(close[t+1] / close[t])`, price `close[t] * exp(pred)`. Never mix log, simple and percentage returns.
- Features live only in `data_pipeline.py` and `kline_model/features.py`; inference reuses them. Any change to `features.py` bumps `FEATURE_VERSION` and needs a retrain; inference refuses a mismatched model. Never pad, drop or reorder columns to make a model load.
- Ensembles: base models → out-of-fold predictions → meta-model. Rows without a real OOF prediction are NaN, never 0 (`models/ensemble.oof_rows`). Fixed-origin forecasts align only through `evaluate.next_day_forecast`.
- Bootstraps: document the resampling unit (month blocks for the gate) and seed. Overlapping windows are not independent.

## Honesty rules (Candle Compass)

- Output is calibrated probabilities, ranges and track records. **Never BUY/SELL/HOLD or personal advice** on the site.
- Model odds show only for served tickers, only for horizons that passed the honesty gate (`kline_model/evaluate.py`), and always next to the normal odds. A failed horizon shows the normal odds and the reason. A run where every horizon fails is a valid outcome; report it as weak.
- Similar-chart odds lead only if their walk-forward Brier beats the normal odds with ≥ 97.5% bootstrap win share (`kline_model/bootstrap.py`).
- A number shown on the site is computed once in `api/` and sent; components never recompute it. Python and JS never duplicate financial maths.
- Quote numbers from `saved_models/kline/report.md` / `meta.json`, never from memory. Update README and `docs/decisions.md` in the same change.

## Artifacts and data

- `saved_models/kline/` (model.onnx, meta.json, report.md) is the served model; Render builds from the repo. Never overwrite it in a smoke run, never commit `.pt` files (`check_diff.py` enforces this).
- Load only project-generated pickles/joblib. Missing or corrupt checkpoint = clear error, never a random or another ticker's model.
- Downloads are separate from training; compute nodes have no internet. Do not refresh committed caches as a side effect.
- The repo may live in OneDrive, which renames `web/dist/assets` to `assets 2` and `web/public` to `public 2`. Rename back; never commit the deletions.

## Security

- `server.py` binds to loopback with Host-header checks. Do not expose it.
- `api/main.py` is public: keep the US-ticker regex, per-IP rate limit (rightmost `X-Forwarded-For` only when `TRUST_PROXY=1`), security headers, generic error bodies, and the SPA path-traversal check. No brokerage or account connectivity.
- Yahoo data via yfinance is used as a personal, non-commercial project (owner decision 2026-12-06).

## Frontend

- Research dashboard: vanilla JS, `textContent` for data, Chart.js instances updated in place, colours only from `css/palette.css` (kept equal to `web/src/palette.css` by `tests/test_palette.py`).
- `web/`: no extra UI or state libraries; no `dangerouslySetInnerHTML` for API data; terms explained through `glossary.ts` / `<Term>`; colours only from `web/src/palette.css` role variables; text contrast ≥ 4.5:1. A change to a page, route or API field updates `web/e2e/site.spec.ts` in the same commit.

## Before every commit

1. Re-read `git diff --cached`: delete duplicated code, dead branches, comments that restate code or narrate history ("now", "fixed", "Step 1"), and docs that no longer match.
2. Match patterns already in the touched area.
3. `scripts/check.sh --staged` must pass. Never `--no-verify`, never weaken `ruff.toml`, `check_diff.py` or a test; fix a false positive in the checker with a test in `tests/test_check_diff.py`.
4. One fix per PR. Use the PR template: verification receipts, what was NOT checked, AI assistance.

## Stop and ask first

- Any change to targets, features, feature timing, splits, metrics, gate thresholds, trading assumptions or model selection.
- Expensive cluster/GPU runs or sweeps; any retrain or refresh of committed caches or `saved_models/`.
- New dependencies, frameworks, or anything that widens the API's or server's exposure.
- When code and docs disagree on a critical contract, or when the only way to pass a check is to weaken it.

## Reporting

Say exactly which commands ran and what they printed; "not run" when not run. Never "all tests pass" for a suite you did not run, never "verified" for code inspection.
