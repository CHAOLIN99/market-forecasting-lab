# K-line model v3: data plan and relationship map

Status: **APPROVED 2026-12-05** (decisions 1-10). Steps 1-3 of section 14 are done (PRs #10-#17); steps 4-5 run on the BYU cluster (README, "Training on the cluster").
Drafted 2026-12-05.

## 1. Goal

Give a beginner calibrated odds that a stock they pick will be higher or lower **one month from now**
(main horizon; 3 months is also predicted), using a broad view of the US market and economy, and beat that stock's normal odds on data the model
never saw. If it can't, the site keeps showing the normal odds (the honesty gate is unchanged).

## 2. Decisions made so far (owner, 2026-12-05)

| Decision | Choice |
|---|---|
| History the model reads | About **5 years** per stock |
| What it predicts | Up/down odds for **1 month and 3 months**; 1 week is dropped |
| Training examples | All S&P 500 and Dow members, plus broad, sector and other ETFs (Russell 1000 dropped, decision 8) |
| Rule for every input | Must pass the three filters in section 5, or it stays out |
| Second outcome | Add "beats the S&P 500" odds next to up/down (section 12) |
| Training | None until this plan is approved |

Why 5 years in, 1 month out fits the research: the two best-documented price effects for individual
stocks are measured on monthly returns over multi-year histories (12-month momentum, 3-5 year
reversal), and the 2022+ test period holds about 58 monthly outcomes, enough for the gate's block
bootstrap. A 1-year horizon would leave about 4 independent test years, too few to verify honestly.

## 3. What the model reads (proposal)

Two views of the same stock, both scale-free and causal (only data known at the close of day t):

| View | Length | Per-step values | What it captures |
|---|---|---|---|
| Daily candles (kept from v2) | last 60 trading days | the 10 current channels | short-term chart shape |
| Monthly candles (new) | last 60 blocks of 21 trading days (~5 years) | block return, high-low range, close vs block high, volume vs median, market (SPY) block return, all scaled by the stock's own volatility | momentum, long-term reversal, how the stock moved with the market |

Monthly blocks end at day t (not calendar months), so there is never a half-finished month and
training and serving compute them identically. A stock needs about 6 years of history before its
first sample (5 years of blocks plus the volatility warm-up). Market-wide context (section 4) is
added to both views as extra channels.

Horizons (decided 2026-12-05): **1 month** (main) and **3 months**. 1 week is dropped: it was the
weakest v2 result and is outside the plan's monthly scope. The 3-month gate uses 6-month bootstrap
blocks, as in v2.

## 4. Relationship map

Each row is a candidate input with its reason, evidence and data. "Candidate" means it still has to
pass the test in section 5; nothing here is accepted yet.

### Stock-level (from the stock's own prices)

| Input | Hypothesis | Evidence | Data | Status |
|---|---|---|---|---|
| Past 12 months' return, skipping the last month | Recent winners keep outperforming for months | Jegadeesh & Titman (1993), momentum | Prices, already cached | Candidate (strong) |
| Past 3-5 years' return | Long-run winners tend to fall back | De Bondt & Thaler (1985), long-term reversal | Prices, needs the 5-year view | Candidate (strong) |
| Daily chart shape (60 candles) | Recent price patterns carry information about the next month | Jiang, Kelly & Xiu (2023): a neural net on chart images predicted 5/20/60-day direction out of sample | Already used | Kept; retested |
| Own volatility | Riskier stocks behave differently | Ang, Hodrick, Xing & Zhang (2006), idiosyncratic volatility | Already used | Kept; retested |
| Sector ETF vs market, past 12 months | Whole sectors trend | Moskowitz & Grinblatt (1999), industry momentum | Sector ETFs + a sector label per stock, **as of each date** | **Excluded for v3** (decision 6): XLRE starts 2015 and XLC 2018, so two sectors miss most of the training period; and today's sector label applied to 2005 is look-ahead (the 2018 GICS change moved large companies into Communication Services). Could return later with a dated sector source |

### Market and economy (same value for every stock on a day)

| Input | Hypothesis | Evidence | Data and timing | Status |
|---|---|---|---|---|
| S&P 500 return and trend | Market direction moves most stocks | Moskowitz, Ooi & Pedersen (2012), time-series momentum | SPY, already used | Kept; retested |
| VIX | Fear level changes near-term odds | Mixed at monthly horizons | FRED VIXCLS, lagged 1 day, already used | Kept; retested |
| Yield curve: 10-year minus 3-month Treasury | Inversions come before recessions and weak markets | Fama & French (1989); Estrella & Mishkin (1998) | FRED DGS10, DGS3MO, daily from 1981; lag 1 day | Candidate |
| Credit spread: Moody's Baa minus 10-year Treasury | Rising spreads signal financial stress | Fama & French (1989); Gilchrist & Zakrajšek (2012) | FRED BAA10Y (daily, 1986+; verify availability). Not ICE BofA: FRED keeps only 3 years of it since April 2026 | Candidate |
| Small caps vs large caps (IWM vs SPY) | Risk appetite | Weak, mostly descriptive | ETFs, cached | Test; low expectation |
| US dollar (broad index) | Global money flows, exporters' earnings | Weak market-wide; sector-specific | ICE dollar index DX-Y.NYB (Yahoo, long history); FRED DTWEXBGS starts only in 2006. Yahoo-only, like the site's prices | Test; low expectation (owner: keep, 2026-12-05) |
| Oil | Energy costs, inflation | Driesprong, Jacobsen & Maat (2008), but contested | FRED DCOILWTICO or USO | Test; low expectation (owner: keep, 2026-12-05) |
| Gold | Inflation and fear hedge | Weak and inconsistent for stock returns | Gold futures GC=F (Yahoo, from ~2000); GLD starts only in late 2004. Yahoo-only, like the site's prices | Test; low expectation (owner: keep, 2026-12-05) |

### Excluded, with the reason

| Input | Why it's out |
|---|---|
| Bitcoin | Data starts in 2014, so it overlaps under 4 years of the training period (ends 2017): too little to learn from or verify. No long-run evidence for stock returns. |
| Valuation (P/E, dividend yield, CAPE) | Among the stronger long-horizon results (Campbell & Shiller 1988), but needs fundamentals data the project doesn't have. Possible later, with a fundamentals source. |
| ICE BofA high-yield spread | FRED serves only the last 3 years since April 2026; replaced by BAA10Y. |

## 5. The three filters every input must pass

1. **Hypothesis:** a written reason it should change a stock's 1-month up/down odds (column above).
2. **Evidence:** published, peer-reviewed work for the relationship at roughly this horizon.
3. **Our own test, before any full training run, on training and validation data only:**
   - Fit a logistic model on the training period with the stock's normal odds as a fixed offset
     (`logit(normal) + w * input`), so it can only win by adding information.
   - Score it on validation (2018-2021): log loss vs the normal odds, plus the month-block bootstrap
     with the gate's block lengths (3 months for 1m, 6 months for 3m).
   - Keep the input for an outcome if validation log loss improves and the bootstrap win share is at
     least **0.975** for that outcome (decision 7). An input kept for one outcome only is
     recorded that way.
   - Many tests are run (about 10 inputs x 2 outcomes x 2 horizons, roughly 40). At 0.90 about 4 of
     them would pass by luck if no input carried information; at 0.975, about 1. As a check, the same
     screen is also run on a placebo input (a real input shifted by a whole number of years, so it
     keeps its shape but loses its timing); a placebo that passes means the screen is too loose.
   - Then test the kept inputs together, to catch ones that only repeat each other.
   - Record every result (kept or dropped), the number of tests and the placebo results in section 7.
   - Implemented in `kline_model/screen.py`; the inputs and their timing are `features.candidate_inputs`
     (context series lagged one trading day; the joint check is backward elimination on validation
     log loss, so one of two inputs that repeat each other is kept).
   - The 2022+ test period is not touched. It is used once, by the full run's honesty gate.

The daily chart shape (60 candles) is a whole window, not one number, so it can't be screened this
way. It is kept on the strength of the v2 design and the published evidence, and judged only by the
full run's honesty gate.

Validation is reused for input selection, the sweep, epoch choice, the calibration slope `a` and the
normal-odds weight `w` (section 13). Each reuse makes validation scores look better than they are,
which is why only the test-period gate counts.

History rule: an input must cover the whole training period (first windows ~2002). Series that
start later are not padded or back-filled; they use a longer-history source or are dropped.
Start dates in section 4 are to be confirmed when the data is downloaded.

Validation is also used to pick the training epoch, so it is not a clean second test: the honesty
gate on the untouched test period stays the only verdict that reaches the site.

## 6. Training examples (universe)

| Group | About | Source (development) | Note |
|---|---|---|---|
| S&P 500 + Dow members | 498 stocks | S&P 500 list from github.com/datasets/s-and-p-500-companies (retrieved 2026-12-05; all 30 Dow stocks are members); one share class per company (GOOG, FOX, NWS left out); TECH and AES left out (Yahoo returned one day of prices); prices from Yahoo | Today's members only: survivorship bias (failed or removed companies are missing) |
| Broad ETFs | SPY, VTI, QQQ, DIA, IWM, MDY | Yahoo | |
| Sector ETFs | the 11 Select Sector SPDRs | Yahoo | XLRE (2015) and XLC (2018) reach the ~6-year history needed for a first sample only in 2021-2024, so they add no training samples |
| Style ETFs | IVE (value), IVW (growth) | Yahoo | |
| Bond and commodity ETFs | TLT, IEF, HYG, LQD, GLD, SLV | Yahoo | **Training only** (decided 2026-12-05): no model odds on the site |

Every group above also lacks newer tickers' early years: a stock that listed after ~2012 has no
training samples, only validation or test ones.

The site serves Yahoo prices too, as a personal, non-commercial project (owner decision 2026-12-06),
so the model is trained and served on the same source. Yahoo has no delisted tickers, so survivorship
bias stays (see decision 9).

Download of 2026-12-05 (`python -m kline_model.data --refresh`, Yahoo + FRED, development only):
all 523 universe tickers downloaded, none failed; prices run from 1996-12-05 (the 30-year window)
to 2026-12-04, and no ticker misses a SPY trading day inside its own history or has non-positive or
missing prices. 455 tickers start by 2011 and so can have training samples; 68 start later
(META, ABBV, PYPL, UBER, PLTR, ... and spin-offs such as FDXF and HONA from 2026) and add only
validation or test samples, or none. Context series: VIX from 1990, DGS10 1962, DGS3MO 1981,
BAA10Y 1986, oil 1986 (FRED); dollar index 1996, gold futures 2000 (Yahoo).

## 7. Filter results

Screen of 2026-12-05 (`python -m kline_model.screen --out results/kline_screen`; full table in
`results/kline_screen/screening.md`). Data: the download in section 6. 11 inputs x 4 outcome/horizon
pairs = 44 tests on the 500 served tickers, every served training row (1,434,997, through 2017) and
435,368 validation rows (2018-2021). With no signal anywhere about 1.1 tests would pass by luck. The
test period was not read. Context series use the previous trading day's value, except WTI oil, which
uses the value 5 trading days back: on the download day FRED's oil series was 3 trading days behind
the others, so a one-day lag would have read prices not yet published (`features.CONTEXT_LAG`).

**Placebos: 6 of 44 passed** (momentum on up 3m, beat 1m and beat 3m; VIX on beat 1m and 3m; the
dollar on beat 1m), against about 1 expected. By this section's own rule the screen was too loose.
Two causes fit the results. Momentum shifted 5 years back still describes the same stock (its long-run
trait), so it can win without any timing information: on beat 3m the placebo gained more than the real
input (17.4 vs 12.2 x1e-4). Market-wide series (VIX, the dollar) are one number per date, and over
4 validation years a slowly drifting series can win most month-block resamples whatever its timing.
The rule was therefore tightened before anything was kept: **a test counts only if the input passes
and its own placebo fails the same test** (`screen.counts`).

How the result was reached, in order (all on training and validation only):
1. First run: 600,000 sampled training rows, oil lagged one day. Kept: momentum, volatility, S&P
   trend, VIX, credit spread, oil (up); term spread (beat).
2. Oil's lag corrected to 5 days. Momentum's joint-check margin went from just negative to just
   positive (0.07 x1e-4); otherwise the same.
3. With the inputs added to the model, the pool lost the days where oil's 12-month change can't be
   computed (WTI closed below zero in April 2020), so the 600,000-row sample was drawn again. On the
   new sample credit spread fell below 0.975 and volatility left the joint check. A pass that flips
   when a different training sample is drawn is sampling noise, so the screen now fits on every
   served training row (`--train-samples 0`, the default) and its result is final:

| Input | Passed alone (placebo failed) | Kept after the joint check |
|---|---|---|
| mom_12_1 (12-month momentum) | up 1m | up (leaving it out costs 0.5-0.6 x1e-4) |
| log_sigma (volatility) | up 1m, up 3m | no; stays a model input anyway (it scales every other input) |
| spy_trend (S&P 500 12-month trend) | up 1m, up 3m | up |
| vix | up 1m, up 3m | up (already a model input: the daily VIX channel) |
| oil_12m (WTI, 12-month change, 5 days back) | up 3m | up |
| term_spread (10y - 3m Treasury) | beat 1m | beat |
| credit_spread (BAA10Y) | none (up 3m win share 0.974) | no |
| rev_5y_1y, small_vs_large, dollar_12m, gold_12m | none | no |

So the model gains four scalar inputs: `mom_12_1`, `spy_trend`, `oil_12m` and `term_spread`
(`features.SCREENED`), from the stock's prices, SPY and FRED (no Yahoo-only series is kept, so serving
needs no new licensed source). Re-running the screen with these inputs in the model gives the same list.

Weaknesses to keep in mind when reading the full run:
- Three of the four kept "up" inputs are market-wide timing. Validation holds about 48 months of one
  market path, and the placebo results show date-level series can pass by luck. The 2022+ honesty
  gate is the real check.
- oil_12m passed only for 3 months (win share 0.996), and 2020's oil crash and rebound fall inside
  validation.
- mom_12_1's placebo passed on three other tests, so its passes may reflect a lasting trait of each
  stock more than timing.
- The beat outcome is not served (decision 9); term_spread is kept for it on one horizon only.

## 8. Expectations

- Most published market predictors fail out of sample (Welch & Goyal 2008). The filters exist for that reason.
- Machine-learning studies of monthly US stock returns find real but small predictability
  (Gu, Kelly & Xiu 2020). Odds near 50-60% that are well calibrated are a good outcome; large
  edges would be suspicious.
- The v2 model never beat the normal odds. More data and better inputs improve the chances, not the guarantee.
- The normal odds were too optimistic in 2022+ (3-month: ~70% predicted vs 58% actual). Section 13
  tries a fix but does not expect it to remove the gap.
- The 3-month gate is close to unreachable: 2022+ holds about 19 non-overlapping 3-month periods,
  about 10 six-month bootstrap blocks. A 97.5% win share and ECE <= 0.03 on that few independent
  periods would need a large edge. A 3-month failure is the expected outcome and will be reported as such.

## 9. Code changes after approval (summary)

- `kline_model/features.py`: monthly-block view and approved context channels, horizons 1m and 3m
  (1w removed); `FEATURE_VERSION` 3.
- Site and API: 1 week disappears everywhere. `api/analysis.py` (similar-charts odds, track record,
  normal odds) uses the same `HORIZONS` list, and `web/src/api.ts` types `HorizonKey` as 1w/1m/3m.
- `kline_model/data.py`: download the new universe, ETFs and FRED series; record source and dates.
- `kline_model/universe.txt`: the section 6 list, with each ticker marked as served or training-only.
  `meta.json` then records two lists: `data.tickers` (everything trained on) and a new
  `data.served` (stocks and stock ETFs). The site gives model odds only for `data.served`;
  bond and commodity ETFs get the `not_covered` message like any other ticker outside it.
  The honesty gate is computed on served tickers only, so its verdict matches what the site shows.
- `kline_model/model.py`: a second encoder for the monthly view.
- A screening script for section 5, run on the login node or locally (cheap, no GPU).
- Epoch choice: validation picks one epoch by the mean up/down log loss over both horizons (epoch 0 =
  the normal odds still wins ties). "Beats the S&P 500" does not count, since it is not served
  (decision 9; changed from both outcomes 2026-12-06, owner-approved; sweep results before that
  date ranked settings on both outcomes). Each head's
  calibration slope `a` is then fitted on validation separately, so a head the chosen epoch didn't
  improve is pulled back toward its normal odds (approved by the owner 2026-12-05).
- Speed changes already approved: data kept on the GPU with BF16, a small-sample sweep before the
  full run, and Muon as an optimizer option compared on validation only. Implemented as
  `--gpu-data`, `--bf16` (training steps only; validation, the gate and the export stay float32),
  `--optimizer muon`, and `--sample 40 --validate-only` in `scripts/sbatch_kline_sweep.sh`.
- No model is deployed today (the site reports `not_deployed`); that stays so until a v3 run is produced and checked.

## 10. Open decisions for the owner

1. ~~Horizons~~ **Decided 2026-12-05: 1 month + 3 months; 1 week dropped.**
2. ~~Bond and commodity ETFs~~ **Decided 2026-12-05: training only, no model odds on the site.**
3. ~~Gold, oil and the dollar~~ **Decided 2026-12-05: keep as test inputs; section 5 decides.**
4. ~~Normal-odds optimism~~ **Decided 2026-12-05: fix as part of v3** (section 13).
5. ~~Outcome: keep "up vs down" alone, or also predict "beats the market"?~~ **Decided 2026-12-05: add it** (section 12).
6. ~~Sector input~~ **Decided 2026-12-05: dropped for v3** (no dated sector source; XLRE/XLC too short).
7. ~~Screening threshold~~ **Decided 2026-12-05: bootstrap win share >= 0.975, plus the placebo check.**
8. ~~Russell 1000 member list~~ **Decided 2026-12-05: dropped.** No member list with clear terms of use; the universe is S&P 500 + Dow members plus the ETFs.
9. ~~"Beats the S&P 500" on the public site~~ **Decided 2026-12-05: built and gated in v3, but not shown publicly** until it is rebuilt with delisted tickers (a source other than Yahoo) and passes the gate again.
10. ~~Pooled rate at serving time~~ **Decided 2026-12-05: stored at training in `meta.json`; the site uses the latest value and shows its date** (section 13).

## 11. Comparison with other projects (surveyed 2026-12-05)

Other projects can't confirm this plan will work on our data; only section 5 and the honesty gate can.
What they show is which design choices held up elsewhere.

| Design choice | Our plan | Others | Fit |
|---|---|---|---|
| Candlestick input | 60 daily + 60 monthly-block candles | Jiang, Kelly & Xiu (JF 2023): CNN on chart images, 5/20/60-day up/down probability, out-of-sample signal that fades with horizon. Kronos (AAAI 2026): K-line foundation model, context up to 512 candles | Matches |
| Pooled model across many stocks | ~500 stocks + ETFs | Qlib, Kronos and Jiang-Kelly-Xiu all pool thousands of stocks | Matches |
| Outcome | Absolute up/down | Qlib and Kronos are scored on **cross-sectional ranking** (Rank IC: which stocks beat the others); Jiang-Kelly-Xiu evaluate with long-short portfolios | **Gap: see below** |
| Size of edge expected | Small | Qlib LightGBM on Alpha158 (Chinese CSI 300 stocks): IC about 0.04-0.05, i.e. weak but real | Matches |
| Off-the-shelf foundation models | Not used | Zero-shot Chronos and TimesFM had negative R² and ~51% direction on daily excess returns (arXiv 2511.18578) | Matches |
| Pretrained K-line model (Kronos) | Not used | Pretrained on 12B+ candles from 45 exchanges, likely including 2022+ | Using it would leak our test period into training, so the honesty gate would no longer be clean |
| Pre-set, recorded tests | Section 5 filters | A preregistered evaluation of foundation models on index-futures returns (arXiv 2611.12141) uses the same idea | Matches |
| Claude skills for stocks | n/a | Prompt-based analysis aids (fundamentals, DCF, chart reading); none publish a tested track record | Not evidence either way |

**The gap.** Momentum and long-term reversal, our two strongest candidates, predict how a stock does
**relative to other stocks**, and the projects above are scored the same way. Whether a stock is
up or down over a month is mostly decided by the whole market, which is much harder to predict.
So the v3 inputs may sharpen "beats the market" odds while barely moving absolute up/down odds away
from the normal odds. The owner approved adding a "beats the S&P 500" outcome (section 12).

Sources: Jiang, Kelly & Xiu, "(Re-)Imag(in)ing Price Trends", Journal of Finance 78(6), 2023;
"Kronos: A Foundation Model for the Language of Financial Markets", arXiv:2508.02739 / AAAI 2026 (github.com/shiyu-coder/Kronos); microsoft/qlib examples/benchmarks README;
"Re(Visiting) Time Series Foundation Models in Finance", arXiv:2511.18578;
arXiv:2611.12141 (preregistered TSFM evaluation).

## 12. Second outcome: "beats the S&P 500" (approved 2026-12-05)

**Question it answers:** "Will this stock do better than the S&P 500 over the next month?"
Shown next to the up/down odds, never instead of them.

| Item | Definition |
|---|---|
| Label at day t, horizon h | 1 if `log(close[t+h] / close[t]) > log(spy[t+h] / spy[t])`, else 0. Strictly greater, so a tie counts as "did not beat". |
| Prices | Split- and dividend-adjusted closes for both (yfinance `auto_adjust=True`), so it is total return vs total return. |
| Horizons | 1 month and 3 months, as for up/down. |
| Normal odds | The stock's own share of past h-day periods in which it beat SPY, over the last ~10 years, using only outcomes already known at t (same rule as the up/down normal odds). |
| Model output | A second probability head, anchored on these normal odds and calibrated the same way: `p = sigmoid(prior + a*(z - prior))`, `a` fitted on validation only. |
| Honesty gate | The same checks as up/down, separately per horizon: Brier and log loss below the normal odds, ECE <= 0.03, block-bootstrap win share >= 0.975. A failed horizon shows the normal odds and the reason. |
| Who gets it (once public, decision 9) | Stocks and stock ETFs in the served list (section 9). Not bond or commodity ETFs, not SPY, and not funds that track the whole US market (VTI, VOO, IVV), whose result vs SPY is mostly tracking noise. |
| Filter 3 (section 5) | Every candidate input is screened on both outcomes; results are recorded per outcome. |
| Survivorship | Stronger here than for up/down: today's survivors beat SPY in their past almost by construction, so these normal odds lean high, and the 2022+ test only holds companies still listed in 2026. The gate result applies to survivors. It stays off the public site until rebuilt with delisted tickers (needs a source other than Yahoo) and gated again (decision 9). |

**Wording on the site (once public):** "Chance it beats the S&P 500 over the next month", with a glossary entry
that explains "the market" and says this is a comparison, not a forecast that the stock will rise.
A stock can beat the market and still lose money if the market falls.

**What changes in code (after the plan is approved):** label and normal-odds columns in
`kline_model/features.py` (part of `FEATURE_VERSION` 3), a second head in `kline_model/model.py`,
and the gate and report per outcome in `kline_model/train.py`. Only once it may be shown publicly
(decision 9): a second block in the API response (`api/main.py`, `kline_model/inference.py`) and a
new card section plus glossary entry in `web/`. Until then its results appear only in the training report.

## 13. Fixing the normal odds (approved 2026-12-05, part of v3)

**Problem.** In the v2 test period (2022+) the normal odds were too optimistic: at 3 months the
average was ~70% up against 58% actual (calibration error 0.079; 1 month: 0.053). They are both what
the site shows when the model fails and the baseline the model must beat, so they must be
calibrated themselves.

**Likely causes.** Mostly the market itself: 2022 was a bear year after a decade of rising prices,
so every stock's 10-year up rate was high going in. Smaller parts: each stock's own rate is noisy,
and today's surviving large caps had unusually good past decades (survivorship). No fixed
historical up rate can stay calibrated when the market turns, so this section measures and shows the
problem; it does not promise to remove it.

**Partial fix tried: shrink each stock's rate toward the pooled rate.** This removes per-stock
noise only. The pooled rate was itself high before 2022, and `w` is fitted on 2018-2021, mostly a
rising market, so it is not expected to close the 2022+ gap.

    normal = w * (stock's own rate) + (1 - w) * (pooled rate of all served tickers)

- Both rates use only outcomes known at day t (same rolling ~10-year window as now).
- One weight `w` in [0, 1] per horizon and outcome (up/down, beats S&P 500), fitted on the
  **validation** period by log loss. `w = 1` is today's rule, so the fix can only be chosen if it helps there.
- The same rule produces the "beats the S&P 500" normal odds.
- The model stays anchored on these normal odds, so a better baseline also makes the model's job harder.

**Serving (decision 10, 2026-12-05).** The pooled rate needs every served ticker's prices, which
the site does not load per request. Training stores the pooled-rate series per horizon and outcome
in `meta.json`; the site uses its latest value and shows its "as of" date. A rolling 10-year rate
moves slowly, so the staleness is small, but it is shown rather than hidden.

**What the site shows (the main part of this section).** The normal odds get their own track record (test-period calibration
table), shown like the model's, so a beginner can see how reliable even the fallback is.

**Disclosure.** We found this problem by looking at the 2022+ test period. The fix is chosen on
validation only, but the decision to fix it was informed by the test period, so v3's report must
say the test period is no longer completely untouched for the normal odds (AGENTS.md, time-series correctness).

## 14. Order of work after approval

On 2026-12-05 the owner waived the check-ins for steps 1-3 and asked for the work to continue step by
step up to the point where cluster training can start; each step was merged only after CI passed.

1. **Code, no data or training:** universe file with served/training-only marks, downloads for the
   new ETFs and context series, monthly-block features, both outcomes, the normal-odds shrinkage,
   the screening script, the approved speed changes. Tests with hand-checkable examples for every
   new feature and label (timing, no look-ahead). **Done** (PRs #10-#14).
2. **Download** (needs internet: login node or this Mac). Report start dates, gaps and failed tickers. **Done** (section 6, PR #15).
3. **Screening (section 5):** simple logistic fits on training data, scored on validation. These are
   cheap regressions, not network training, and touch no test data. Results go into section 7, and
   the owner approves the final input list. **Done** (section 7, PRs #16-#17; the owner waived approval).
4. **Small sweep** on 20-40 tickers to pick settings (validation only): `scripts/sbatch_kline_sweep.sh`.
   Rule, fixed before it runs: take the setting with the lowest best validation log loss; if every
   setting's best epoch is 0 (none beats the normal odds), keep the defaults. **Done 2026-12-06**
   (`results/kline_sweep/`, 40 tickers drawn, 39 after the history filter): only `wide` (`--d-model 96`) beat the
   normal odds, val log loss 0.66972 vs 0.67092; the other five stayed at epoch 0. By the rule, `wide` won.
5. **One full cluster run** (`scripts/sbatch_kline.sh` plus the sweep's flags). The honesty gate on
   2022+ decides what reaches the site. **Done 2026-12-06** (`sbatch --mem=96G scripts/sbatch_kline.sh
   --d-model 96`; 506 tickers trained, 500 served; `saved_models/kline/report.md`). Validation picked
   epoch 0, so the model's odds equal the normal odds and every probability gate failed:

   | Outcome | Horizon | Brier (= normal odds) | Brier logistic | ECE | AUC | Gate |
   | --- | --- | ---: | ---: | ---: | ---: | --- |
   | up | 1m | 0.25090 | 0.25063 | 0.0430 | 0.474 | fail |
   | up | 3m | 0.25067 | 0.25050 | 0.0608 | 0.483 | fail |
   | beat | 1m | 0.25044 | 0.24977 | 0.0259 | 0.505 | fail |
   | beat | 3m | 0.25087 | 0.25017 | 0.0451 | 0.517 | fail |

   The likely range covered 78.9% (1m) and 80.5% (3m) of test outcomes, and the volatility forecast's
   error was 0.254 against 0.283 for "same as last year" and 0.279 for the typical ratio (win share
   1.00): both pass and are shown. Blending with the pooled rate lowered the normal odds' test ECE from
   0.053/0.079 (first full run) to 0.043/0.061, still above 0.03; when they said 60-65% for 1 month,
   50.6% went up. The logistic baseline's Brier is slightly below the normal odds' on all four rows; it
   is a reference, not gated or served, and the test period has now been seen, so choosing it
   from these numbers would be tuning on test.

   **Mac retrain (2026-12-06), now served.** Same data and settings without BF16 or GPU-resident
   data, with the training rules fixed that day (one normal-odds clip, epoch chosen on up/down only,
   the stricter volatility gate). Validation again picked epoch 0, so the up/down and beat rows above
   are unchanged. Volatility MAE 0.253 vs 0.283 / 0.279 with block win share 1.00 against each
   baseline (3-month blocks): it passes. The likely range stored with this network was recalibrated
   without retraining, walk-forward (approved 2026-12-06). Each January the five volatility groups
   get a new lower scale and a new upper scale, fit on served rows from 2018-01-01 whose 63-day
   outcome is already known, and that year is scored out of sample. The site serves the fit on every
   such row known by 2026-12-04. Walk-forward coverage is 78.1% (1 month) and 78.9% (3 months)
   (`saved_models/kline/report.md`): inside 74–86%, so the range is shown. By year, 1 month is
   76.5 / 78.6 / 81.3 / 78.9 / 74.6% and 3 months is 77.5 / 76.3 / 82.1 / 77.9 / 81.2% (2022 through
   2026). The highest-volatility group is still under 74% in several of those years (the report lists
   each group); the gate checks the pooled coverage.

The cluster account ends about 2026-12-30 and will not be renewed; the model is committed in
`saved_models/kline/` so the site does not depend on it.
