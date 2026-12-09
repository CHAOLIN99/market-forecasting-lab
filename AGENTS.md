# AGENTS.md: market-forecasting-lab

Agent instructions (`CLAUDE.md` is a symlink to this file). Budget: 120 lines, checked in CI. Only what the code does not tell you. Decisions, their history and known gaps: [docs/decisions.md](docs/decisions.md). Read it before touching model, data or site behaviour.

**Optimize for a forecast and evaluation that survive independent scrutiny, not for a better-looking number.**

## Two products, one repo

1. **Research pipeline**: next-day log-return forecasts for `config.TICKERS` (benchmark `^GSPC`). `data_pipeline.py` → `models/` → `evaluate.py` → `report.py`; vanilla-JS dashboard (`dashboard.html`, `js/`, `css/`) served by `server.py`.
2. **Candle Compass**: public beginner site. FastAPI `api/` + pooled K-line model `kline_model/` (ONNX at serve time, no torch) + React/Vite/TS `web/`. Universe: `kline_model/universe.txt`.

Neither imports the other's internals. No hardcoded ticker lists elsewhere. No build step or framework for the research dashboard; no database anywhere.

## Commands

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt -r api/requirements.txt -c constraints.txt
.venv/bin/python -m pytest tests -q                     # API + model tests
scripts/check.sh --staged                               # pre-commit gate (git config core.hooksPath .githooks)
.venv/bin/uvicorn api.main:app --port 8000              # API (dev)
cd web && npm run dev                                   # site on :5173, proxies /api
cd web && npx tsc -b && npx eslint . && npx vite build && npx playwright test
python -m kline_model.train --limit 40 --epochs 3 --epoch-samples 60000 --out <scratch>  # smoke run; never into saved_models/kline
```

CI (`ci.yml`) runs `scripts/check.sh --base`, pytest with a changed-lines coverage report, and Playwright on every PR. Env vars: [docs/candle-compass.md](docs/candle-compass.md). Training runs on a Mac now (docs/candle-compass.md, "Training without the cluster").

## Time-series correctness (highest risk)

- Splits are chronological: train ≤ 2017-12-31, validation 2018–2021, test 2022+; a sample belongs to a split only if its 63-day outcome is known inside it. Never shuffle; never tune anything (epochs, thresholds, features, model choice) on test.
- Fit scalers, imputers and selectors on train only. No backward fill of predictors; no forward fill of prices or technical features.
- Release lags are methodology: FRED monthly 45 days (`data_pipeline`), daily context 1 trading day, WTI oil 5 (`kline_model/features.CONTEXT_LAG`).
- Research target `y = log(close[t+1] / close[t])`. Never mix log, simple and percentage returns.
- Features live only in `data_pipeline.py` and `kline_model/features.py`. Any change to `features.py` bumps `FEATURE_VERSION` and needs a retrain; never pad, drop or reorder columns to make a model load.
- Ensembles use out-of-fold predictions; rows without one are NaN, never 0 (`models/ensemble.oof_rows`). Fixed-origin forecasts align only through `evaluate.next_day_forecast`.
- Bootstraps: state the resampling unit and seed; overlapping windows are not independent.

## Honesty rules (Candle Compass)

- Calibrated probabilities, ranges and track records only. **Never BUY/SELL/HOLD or personal advice.**
- Model odds show only for served tickers and gate-passing horizons (`kline_model/evaluate.py`), always next to the normal odds. A failed horizon shows the normal odds and the reason. All horizons failing is a valid result: report it as weak.
- A number on the site is computed once in `api/` and sent; components never recompute it, and Python and JS never duplicate financial maths.
- Quote numbers from `saved_models/kline/report.md` / `meta.json`, never from memory, and update README and `docs/decisions.md` in the same change.

## Artifacts, data, security

- `saved_models/kline/` is the served model (Render builds from the repo). Never overwrite it in a smoke run; never commit `.pt` (`check_diff.py` enforces it). Load only project-generated pickles; a missing checkpoint is a clear error, never a fallback model.
- Downloads are separate from training. Don't refresh committed caches as a side effect.
- `server.py` stays on loopback. `api/main.py` is public: keep the ticker regex, per-IP rate limit (`X-Forwarded-For` only with `TRUST_PROXY=1`), security headers, generic error bodies and the SPA path-traversal check. No brokerage connectivity.
- The repo may live in OneDrive, which renames `web/dist/assets` → `assets 2` and `web/public` → `public 2`. Rename back; never commit the deletions.

## Frontend

- Colours only from `css/palette.css` / `web/src/palette.css` (kept equal by `tests/test_palette.py`); text contrast ≥ 4.5:1; `textContent` / no `dangerouslySetInnerHTML` for data; terms explained through `glossary.ts` / `<Term>`; no extra UI or state libraries.
- A change to a page, route or API field updates `web/e2e/site.spec.ts` in the same commit.

## How to work

- Write the least code that does the task: no unrequested features, no abstractions for one-time code, no error handling for impossible cases. Search for an existing helper first; match the surrounding style.
- Comments explain why; no history narration ("now", "fixed", "Step 1"). Delete dead branches and docs that no longer match.
- Never `--no-verify`, never weaken `ruff.toml`, `check_diff.py` or a test; fix a checker false positive with a test in `tests/test_check_diff.py`.
- One fix per PR, with the template: verification receipts, what was NOT checked, AI assistance. Report exact commands and output; "not run" when not run.

## Stop and ask first

- Any change to targets, features, feature timing, splits, metrics, gate thresholds or model selection.
- Any retrain, sweep, or refresh of committed caches or `saved_models/`.
- New dependencies, or anything that widens the API's or server's exposure.
- When code and docs disagree on a critical contract, or the only way to pass a check is to weaken it.
