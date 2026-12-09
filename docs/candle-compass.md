# Candle Compass

> Educational tool, not financial advice. The site shows calibrated probabilities, ranges and track records, never buy or sell signals.

## Status (as of 2026-12-06)

The research results were removed on 2026-12-05 because they predated fixes to ensemble fitting and baseline alignment. The K-line model was trained under the v3 data plan ([docs/kline_data_plan.md](kline_data_plan.md)) on the BYU cluster and retrained on a Mac on 2026-12-06 with the same Yahoo data; the Mac model is committed in `saved_models/kline/`. Now:

- the Candle Compass site serves that model. Its up/down odds failed the honesty gate on both horizons, so the site shows the normal odds and says why; the likely range and the volatility forecast passed and are shown (`saved_models/kline/report.md`);
- the research dashboard shows "Dashboard data not found" until `run_experiment.py` regenerates `results/`;
- the site is live (2026-12-05): GitHub Pages serves `web/`, and the API runs on Render's free plan at <https://candle-compass-api.onrender.com> with Yahoo Finance prices via yfinance (`API_BASE` is set to that address). The free plan sleeps after about 15 idle minutes, so the first visit after a pause can take up to a minute; the site shows a "waking up" note and pings `/api/health` on load. This is a personal, non-commercial project. Yahoo's terms allow personal use and do not license redistributing its data; the owner accepts that for this project (2026-12-06). Hugging Face was considered and dropped: its Docker Spaces need a paid plan.
- search lists each US ticker once: the `/api/search` route drops foreign listings (e.g. `SHOP.TO`) and repeated tickers.

The first K-line run (2026-12-05, 181 tickers) is in git history (commit `3b2b0c7`). It failed the gate on all three horizons: validation picked epoch 0, so its up/down odds equalled the normal odds (test AUC 0.49–0.50). Its likely range (79–81% test coverage) and volatility forecast passed. The normal odds themselves were not well calibrated on 2022+ for 1 month and 3 months (ECE 0.053 and 0.079).


## What it shows

An interactive website (React + FastAPI) for people with no investing experience. Pick any stock or fund and it shows:

- **At a glance:** three plain answers at the top of each stock page (past 12 months, how bumpy, how often it was higher a month later), using the same figure the detailed cards lead with. The details sit below, so a first-time reader is not shown everything at once.
- **Up % / Down % forecast** from a deep-learning model trained on many stocks. It is shown only for horizons where the model beat the stock's normal odds on untouched test data; otherwise the site shows the normal odds and explains why.
- **Candlestick (K-line) chart** with moving averages, Bollinger bands, RSI, volume, and marked candlestick patterns. It opens with only the 50- and 200-day averages; patterns, RSI and bands are one click away.
- **Up-or-down odds** for 1 month and 3 months, from the 50 past moments whose last 40 days looked most like today. These are always shown next to the stock's **normal odds** and a **likely range**. The page shows one normal-odds figure everywhere (`api/main.py`, `_one_normal_odds`): for stocks the model covers, the model's blend of the stock's last 10 years with the covered stocks' average (the figure its test scored); for other stocks, how often it rose over that period across its whole history.
- **Track record:** a walk-forward check over the last 3 years, using only data available at each date. The similar-chart odds count as evidence only if they had a lower Brier score than the normal odds *and* won in at least 97.5% of month-block bootstrap resamples (the model gate's stability check, `kline_model/bootstrap.py`). Otherwise the normal odds are the headline figure and the similar-chart odds are shown smaller as "not reliable here". On 2026-12-05 none of MSFT, AAPL, SPY, NVDA, KO or BRK-A passed on any horizon.
- **Plain-English readings** of trend, momentum, volatility and volume, with hover definitions for every term.
- **Risk:** a level on a fixed volatility scale (under 20% Lower, under 35% Medium, under 55% High), how many times the S&P 500's swings that is, worst fall from a peak, beta, and "$1,000 invested" compared with the S&P 500.
- **Pattern check:** how often each candlestick pattern was actually followed by a rise on that stock.
- **Compare my list:** correlation and diversification across the user's watchlist, which is saved in the browser.
- **Learn the basics:** a short primer (what a stock is, how to read a candle, how to use the site, honest truths) with the method details folded away.
- **Usability:** layout follows Figma's UI design principles (hierarchy, progressive disclosure, consistency, 24 px minimum touch targets, plain button labels). Press `/` to jump to search.
- **Light and dark mode** in one palette: sage `#5D866C`, sand `#C2A68C`, linen `#E6D8C3` and ivory `#F5F5F0`.
- **Favicon:** the bank emoji from Twemoji (CC-BY 4.0), via favicon.io.

The original research pipeline (per-ticker next-day forecasting) is described in [research-pipeline.md](research-pipeline.md). The deep-learning up/down model is described in [Up/down model](#updown-model-deep-learning).

### Run it (development)

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt -r api/requirements.txt -c constraints.txt
.venv/bin/uvicorn api.main:app --reload --port 8000     # API on :8000
cd web && npm install && npm run dev                     # site on http://localhost:5173 (proxies /api)
```

Checks: `scripts/check.sh --staged` runs the diff slop/secret check, `ruff` (`ruff.toml`), the tests and the frontend checks for what you are committing. Enable it as a pre-commit hook once per clone with `git config core.hooksPath .githooks`; CI (`.github/workflows/ci.yml`) runs it on every pull request and merge.

Tests: `.venv/bin/python -m pytest tests`. They run offline with synthetic prices and include a check that the odds at a date don't change when later prices change.

Browser tests (Playwright, `web/e2e/`): `cd web && npx playwright install chromium && npx vite build && npx playwright test`. They start `tests/e2e_api.py` (the real API with synthetic prices) and `vite preview`, then check the home, stock, compare and learn pages on desktop and mobile. `E2E_BASE_URL=<site url> npx playwright test` runs the smoke tests in `web/e2e/live.spec.ts` against a deployed site instead.

CI: `.github/workflows/ci.yml` runs the checks, the unit/API tests and the browser tests on every pull request and merge to `main`; `pages.yml` deploys the site after every merge and then smoke-tests the live site.

### Run it (production)

```bash
cd web && npm ci && npm run build && cd ..
TRUST_PROXY=1 \
  .venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
```

FastAPI serves the built site from `web/dist` and the API under `/api`.

| Variable | Purpose |
| --- | --- |
| `RATE_LIMIT_PER_MIN` | Per-IP limit on `/api/*` (default 60). In-memory, so it applies per worker process |
| `TRUST_PROXY` | `1` to take the client IP from `X-Forwarded-For` when behind a reverse proxy |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins, only needed if the site and API are on different origins |
| `VITE_API_BASE` | Frontend build only: origin of the API when the site is hosted elsewhere (GitHub Pages). Empty means same origin |

**Data licensing:** the site uses Yahoo Finance through yfinance, an unofficial library, as a personal, non-commercial project. A commercial or larger public service would need a provider whose plan covers public display (`api/providers.py` shows how to add one). Yahoo can also throttle requests from cloud servers; the API then returns a 502 with a plain message.

### Host it: GitHub Pages + Render

The site (static files) goes on GitHub Pages and the API on Render, because Pages cannot run Python.

1. **API on Render.** In Render, choose New → Blueprint and select this repository; it reads [render.yaml](../render.yaml). Set `ALLOWED_ORIGINS` to the Pages origin (`https://<github-user>.github.io`, no path). Check that `https://<service>.onrender.com/api/health` returns `{"ok":true,"provider":"yfinance"}`.
2. **Site on GitHub Pages.** In the repository settings, set Pages → Source to "GitHub Actions" (done for this repository), and add a repository variable `API_BASE` (Settings → Secrets and variables → Actions → Variables) with the Render origin, e.g. `https://<service>.onrender.com`.
3. Push to `main` (or run the "Deploy site to GitHub Pages" workflow). The site is then at `https://<github-user>.github.io/<repository>/`; for this repository that is <https://chaolin99.github.io/market-forecasting-lab/>.

The workflow builds with `--base /<repository>/` and `VITE_API_BASE=$API_BASE`, so the browser calls the API directly. Render's free plan sleeps after about 15 idle minutes, so the first page load after a pause can take close to a minute; the site shows a "waking up" note and pings `/api/health` on load.

To run the API in Docker instead of a local Python environment, build the image from the repository root ([Dockerfile](../Dockerfile); `.dockerignore` sends only `api/`, `kline_model/` and the served model's `model.onnx` and `meta.json`):

```bash
docker build -t candle-compass-api .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:5173 candle-compass-api
```

It uses Yahoo prices like the site. The image includes the committed model in `saved_models/kline/`.

To check a Pages-style build locally, build with `VITE_API_BASE=http://127.0.0.1:8000 npx vite build --base /market-forecasting-lab/` in `web/`, run the API with `ALLOWED_ORIGINS=http://localhost:4173`, and serve the build from a folder named `market-forecasting-lab` on port 4173. This repository sits in OneDrive, which sometimes renames `web/dist/assets` to `assets 2` after a rebuild; if a local build shows a blank page, rename it back. Builds on GitHub are not affected.

### Colours

Every colour comes from [web/src/palette.css](../web/src/palette.css): the four palette colours plus a few documented shades. A deeper sage (`#4A6B56`) is used for small text and buttons, because sage itself is 4.1:1 on white and text needs 4.5:1. A terracotta (`#A84F3A`) marks "down", because the palette has no red. Dark mode uses darker shades of the same colours. `web/src/styles.css` maps these onto role variables (`--up`, `--accent`, ...); change a colour in `palette.css`, not in components.

The research dashboard uses the same palette from its own copy, [css/palette.css](../css/palette.css), because it has no build step and doesn't import the site's files. `tests/test_palette.py` fails if the two copies differ, so change both together.

### API

| Route | Returns |
| --- | --- |
| `GET /api/search?q=apple` | Matching stocks and ETFs |
| `GET /api/analyze/{ticker}` | Bars, indicators, patterns, normal and similar-chart odds, track record, readings, risk |
| `GET /api/compare?tickers=A,B,C` | Correlation matrix and diversification numbers for 2–10 tickers |
| `GET /api/docs` | Interactive API docs |

Analyses are cached for 15 minutes per ticker.

### Up/down model (deep learning)

`kline_model/` trains one model on many stocks and funds (`kline_model/universe.txt`: 498 S&P 500 stocks, which include all 30 Dow stocks, and 25 ETFs; bond and commodity ETFs marked `train-only` get no model odds on the site). For 1 month and 3 months ahead it gives:

- **Up % and Down %**, which always add to 100%, calibrated so that "60%" means about 60% of such cases went up;
- a **likely range** (10th–90th percentile return). The low side and the high side are scaled separately in each of five volatility groups. Each January the scales are refit on outcomes already known, and the page serves the fit on every outcome known through the data's last day;
- **next-month volatility** (how bumpy the next month is likely to be);
- **odds of beating the S&P 500**, trained and gated the same way but not shown on the site until it is rebuilt with delisted tickers (`docs/kline_data_plan.md`, decision 9).

**Inputs** (`kline_model/features.py`, used for both training and serving): the last 60 daily candles as scale-free channels (return, gap, wicks, body, volume, distance from the 50/200-day averages), the S&P 500's daily move and the VIX; the last 60 monthly blocks of 21 trading days (~5 years: block return, high-low range, close vs block high, volume, the S&P 500's block return); the stock's volatility; its normal odds of rising and of beating the S&P 500; and four inputs kept by the input screen (`docs/kline_data_plan.md` section 7): the stock's 12-month momentum (skipping the last month), the S&P 500's 12-month trend, WTI oil's 12-month change and the 10-year minus 3-month Treasury spread. Each normal odds is `w × the stock's own 10-year rate + (1 − w) × the pooled rate of all served tickers`, with one `w` per rate fitted on validation (`kline_model/dataset.py`); `meta.json` stores the weights and the latest pooled rates, which the site uses and dates. The report and the site also show the normal odds' own test-period track record. Every value at day t uses only data up to day t's close. A stock needs about 6 years of history before its first sample.

**Model** (`kline_model/model.py`): convolutions and a small Transformer over the daily candles, a second Transformer over the monthly blocks, then four heads. The up/down and beat-the-market heads are each `logit(their normal odds) + learned adjustment`, and the adjustments start at zero, so an untrained model predicts exactly the normal odds.

**Splits** (`kline_model/dataset.py`): train through 2017, validation 2018–2021 (early stopping and the probability calibration), test 2022–today, used once. A sample belongs to a period only if its 3-month outcome also finishes inside that period.

**Calibration** (`kline_model/evaluate.py`): `p = sigmoid(prior + a·(model − prior))`. Only the strength `a` is fitted, on validation. With no intercept, the validation years' market mood can't leak into the odds, and a model without signal falls back to the normal odds (`a → 0`). The likely range is separate. Stocks are split into five groups by the 20/40/60/80% points of log volatility, and each group gets its own lower and upper scale (`calibration[h]["range"]`). The scales are walk-forward (approved 2026-12-06): for a year, the fit uses served rows dated 2018-01-01 or later whose 63-day outcome is already known by that January, and the gate scores 2022+ with those out-of-sample widths (74–86% pooled coverage). The widths the site serves are fit on every such row whose outcome is known. One scale for every stock left quiet names too narrow and volatile names too wide.

**Honesty gate** (computed on the served tickers only): for each horizon and outcome, the site shows the model's odds only if, on the test period, all four checks pass:

1. The Brier score beats the stock's normal odds.
2. The log loss beats the stock's normal odds.
3. The expected calibration error is at most 0.03.
4. The model beats the normal odds in at least 97.5% of block-bootstrap resamples. Whole runs of months are resampled together (3 for 1m, 6 for 3m), because overlapping outcomes make neighbouring months move together.

Otherwise the site shows the normal odds and explains why. The likely range is shown only if its walk-forward coverage on 2022+ is 74–86%. The volatility forecast is shown only if it beats both "same as the past year" and a constant typical ratio (the served stocks' training-period median) by at least 5%, and beats each in at least 97.5% of resamples of 3-month blocks. FRED series enter the model with a lag (one trading day; five for WTI oil, which FRED publishes later), so serving uses exactly the inputs training saw. The API downloads VIX, oil and the two Treasury yields from FRED (cached 6 hours); if any is missing or older than training ever saw (7 days; 12 for oil), the site shows no model odds. The same happens once the pooled rate stored at training is more than a year old (`inference.MAX_POOLED_AGE`); the page then uses each stock's whole-history rate as its normal odds.

**Coverage:** model odds are shown only for served tickers the model was trained and tested on (`meta.json` → `data.served`; `data.tickers` also lists the training-only funds). The test results say nothing about small caps or leveraged ETFs, so other tickers get the similar-chart odds and a note instead.

```bash
python -m kline_model.data                 # cache prices (SPY + universe), VIX and the v3 context series in data/universe/ (sources in _manifest.json); needs internet
python -m kline_model.screen --out results/kline_screen   # screen candidate inputs (plan section 5) on training/validation only; CPU
python -m kline_model.train                # full run; writes saved_models/kline/{model.onnx, meta.json, report.md}
python -m kline_model.train --limit 40 --epochs 3 --epoch-samples 60000 --out /tmp/kline_smoke   # quick check; never into saved_models
python -m kline_model.train --sample 40 --validate-only --out results/kline_sweep/base   # one sweep setting; validation only
python -m kline_model.sweep results/kline_sweep   # compare sweep settings by validation log loss
```

**Training on the cluster** (BYU; steps 4-5 of `docs/kline_data_plan.md` section 14). Both jobs keep the training data on the GPU (`--gpu-data`) and train in BF16 (`--bf16`, CUDA only); validation, the honesty gate and the ONNX export stay in float32, the precision the site runs. `--optimizer muon` uses `torch.optim.Muon` (torch 2.9 or later) for the Transformer and trunk weight matrices and AdamW for the rest. Extra arguments to `sbatch_kline.sh` are passed to `train.py`.

1. Login node (needs internet): `git pull`, then `bash scripts/setup.sh`. It builds `.venv` and downloads the research data and the K-line cache: the 523 universe tickers (SPY included) in `data/universe/`, and the FRED/Yahoo context series (sources and dates in `data/universe/_manifest.json`). Re-run `python -m kline_model.data --refresh` later to update it; a rerun without `--refresh` only fills in missing files.
2. GPU check (a few minutes; the BF16 and on-device paths have only run on CPU/MPS so far): `sbatch scripts/sbatch_kline.sh --sample 25 --epochs 1 --epoch-samples 20000 --validate-only --out results/kline_gpu_check`. The log in `slurm_logs/` should print `device cuda` and write `results/kline_gpu_check/validation.json`.
3. Sweep: `sbatch scripts/sbatch_kline_sweep.sh` (6 array tasks, 40 tickers drawn with seed 0, validation only), then `python -m kline_model.sweep results/kline_sweep`. Take the setting with the lowest validation log loss; if every row's best epoch is 0, keep the defaults (the rule in plan section 14).
4. Full run: `sbatch scripts/sbatch_kline.sh` plus the winning flags, e.g. `sbatch scripts/sbatch_kline.sh --optimizer muon`. It writes `saved_models/kline/` (model.onnx, model.pt, meta.json, report.md) only after the export is checked.
5. Read `saved_models/kline/report.md` and copy `saved_models/kline/` back to your machine. The API loads it automatically (or from `KLINE_MODEL_DIR`) and runs it with onnxruntime, with no PyTorch on the web server. To put it on the site, commit `model.onnx`, `meta.json` and `report.md` in `saved_models/kline/` (the commit check allows only that `model.onnx` and refuses `model.pt`, a pickle); Render rebuilds the API from `main`.

**Training without the cluster.** Running the site needs no training: the committed model, Yahoo prices and FRED series are all it uses. To retrain later on a Mac (CPU or Apple GPU), drop the CUDA-only flags:

```bash
python -m kline_model.data --refresh        # update data/universe/ (needs internet)
python -m kline_model.train --d-model 96 --batch-size 1024 --out /tmp/kline_full   # then compare its report.md with the committed one
```

These are the committed run's settings except BF16 and GPU-resident data, which need CUDA, so a Mac run will differ slightly in its numbers. The committed model was trained and tested on Yahoo prices (the cache `kline_model.data` builds), the same source the site serves. `meta.json` → `training` records the chosen epoch, every epoch's validation loss and the torch version (the committed Mac model has it). Copy the folder into `saved_models/kline/` only if you mean to serve it. The cluster full run took under 2 minutes on one A100. On an M4 Mac (16 GB), the full run above took 26 minutes (about 5 minutes per epoch on the Apple GPU, early stop after 4 epochs) with a 6.4 GB peak. The data cache's last day sets the pooled rate's date, so retrain with refreshed data before that date is a year old.

Read `saved_models/kline/report.md` before trusting anything (the committed one is from the 2026-12-06 Mac run: the up/down and beat odds failed the gate on both horizons, so the site shows the normal odds; the likely range's walk-forward coverage on 2022+ is 78.1% for 1 month and 78.9% for 3 months, and the volatility forecast passed). It lists, per horizon:

- the test Brier and log loss next to the normal odds and a logistic-regression baseline
- the calibration table ("when the model said 55–60%, X% went up")
- the range coverage and volatility accuracy

**Known limits:**

- The universe is today's survivors, which biases the model toward "up". Yahoo has no prices for delisted tickers, so this needs another data source.
- Nearby test samples overlap (3-month outcomes and stocks on the same day move together), which is why the gate resamples whole months.

---

