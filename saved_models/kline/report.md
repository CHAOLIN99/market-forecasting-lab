# K-line model: test report

Created 2026-12-06T18:05:13+00:00. Trained on 506 tickers; tested on the 500 served ones. Train through 2017-12-31, validation through 2021-12-31, test from then to 2026-12-04.

## Up vs down

| Horizon | Test windows | Brier model | Brier normal odds | Brier logistic | Log loss model | Log loss normal | ECE | ECE normal | AUC | Win share (months) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 594,108 | 0.25090 | 0.25090 | 0.25065 | 0.69513 | 0.69513 | 0.0430 | 0.0430 | 0.474 | 0.00 | fail |
| 3m | 573,150 | 0.25067 | 0.25067 | 0.25050 | 0.69548 | 0.69548 | 0.0608 | 0.0608 | 0.483 | 0.00 | fail |

## Beats the S&P 500 (not shown on the site, plan decision 9)

| Horizon | Test windows | Brier model | Brier normal odds | Brier logistic | Log loss model | Log loss normal | ECE | ECE normal | AUC | Win share (months) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m | 591,678 | 0.25044 | 0.25044 | 0.24978 | 0.69403 | 0.69403 | 0.0259 | 0.0259 | 0.505 | 0.00 | fail |
| 3m | 570,804 | 0.25087 | 0.25087 | 0.25018 | 0.69489 | 0.69489 | 0.0451 | 0.0451 | 0.517 | 0.00 | fail |

Normal odds = w x the stock's own 10-year rate + (1 - w) x the pooled rate of the served tickers, w fitted on validation: normal_1m 0.41, normal_3m 0.48, beat_normal_1m 0.43, beat_normal_3m 0.41. Pooled rates as of 2026-12-04: normal_1m 57.9%, normal_3m 61.8%, beat_normal_1m 49.5%, beat_normal_3m 49.0%.
The decision to blend was made after seeing the v2 test period (2022+), so for the normal odds that period is not completely untouched (docs/kline_data_plan.md section 13).

Gate: lower Brier and log loss than the normal odds, ECE <= 0.03, and better in >= 97.5% of block-bootstrap resamples (blocks of {'1m': 3, '3m': 6} months per horizon).

### 1m up vs down: when the model said X%, how often did the stock end higher?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 50%-55% | 15,366 | 54.3% | 56.7% |
| 55%-60% | 452,262 | 58.0% | 55.5% |
| 60%-65% | 126,411 | 61.1% | 50.6% |
| 65%-100% | 69 | 65.2% | 4.3% |

### 1m up vs down: when the normal odds said X%, how often did the stock end higher?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 50%-55% | 15,366 | 54.3% | 56.7% |
| 55%-60% | 452,262 | 58.0% | 55.5% |
| 60%-65% | 126,411 | 61.1% | 50.6% |
| 65%-100% | 69 | 65.2% | 4.3% |


Likely-range (10th-90th percentile) walk-forward coverage on 2022+: 78.1% (target 80%).
Widths are refit each January on outcomes already known (served rows from 2018-01-01 on, never the training period) and scored on that year.
Coverage by year: 2022 76.5%, 2023 78.6%, 2024 81.3%, 2025 78.9%, 2026 74.6%.
2022 by volatility group (lowest to highest): 77.7% / 81.4% / 78.8% / 72.1% / 69.1%.
2023 by volatility group (lowest to highest): 83.2% / 84.6% / 80.7% / 74.7% / 69.5%.
2024 by volatility group (lowest to highest): 83.2% / 80.8% / 80.2% / 80.0% / 79.3%.
2025 by volatility group (lowest to highest): 81.4% / 82.6% / 81.1% / 76.1% / 72.5%.
2026 by volatility group (lowest to highest): 78.6% / 74.8% / 74.9% / 74.1% / 72.2%.

### 3m up vs down: when the model said X%, how often did the stock end higher?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 50%-55% | 6,447 | 53.9% | 56.4% |
| 55%-60% | 89,839 | 58.3% | 58.1% |
| 60%-65% | 297,400 | 62.7% | 58.6% |
| 65%-100% | 179,464 | 67.2% | 54.7% |

### 3m up vs down: when the normal odds said X%, how often did the stock end higher?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 50%-55% | 6,447 | 53.9% | 56.4% |
| 55%-60% | 89,839 | 58.3% | 58.1% |
| 60%-65% | 297,400 | 62.7% | 58.6% |
| 65%-100% | 179,464 | 67.2% | 54.7% |


Likely-range (10th-90th percentile) walk-forward coverage on 2022+: 78.9% (target 80%).
Widths are refit each January on outcomes already known (served rows from 2018-01-01 on, never the training period) and scored on that year.
Coverage by year: 2022 77.5%, 2023 76.3%, 2024 82.1%, 2025 77.9%, 2026 81.2%.
2022 by volatility group (lowest to highest): 84.0% / 82.9% / 76.5% / 75.1% / 70.0%.
2023 by volatility group (lowest to highest): 80.0% / 83.7% / 77.5% / 72.7% / 66.8%.
2024 by volatility group (lowest to highest): 82.0% / 82.9% / 82.2% / 81.0% / 81.3%.
2025 by volatility group (lowest to highest): 86.0% / 84.1% / 79.8% / 71.8% / 67.9%.
2026 by volatility group (lowest to highest): 89.6% / 79.9% / 83.6% / 80.1% / 75.7%.

### 1m beats the S&P 500: when the model said X%, how often did the stock beat the S&P 500?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 40%-45% | 1,571 | 44.7% | 53.3% |
| 45%-50% | 231,081 | 48.6% | 48.2% |
| 50%-55% | 347,590 | 51.7% | 48.4% |
| 55%-60% | 11,436 | 55.6% | 53.9% |

### 1m beats the S&P 500: when the normal odds said X%, how often did the stock beat the S&P 500?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 40%-45% | 1,571 | 44.7% | 53.3% |
| 45%-50% | 231,081 | 48.6% | 48.2% |
| 50%-55% | 347,590 | 51.7% | 48.4% |
| 55%-60% | 11,436 | 55.6% | 53.9% |


### 3m beats the S&P 500: when the model said X%, how often did the stock beat the S&P 500?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 40%-45% | 14,440 | 44.1% | 50.4% |
| 45%-50% | 205,832 | 48.1% | 45.1% |
| 50%-55% | 288,850 | 52.2% | 46.9% |
| 55%-60% | 61,282 | 56.5% | 49.7% |
| 60%-65% | 400 | 60.2% | 56.8% |

### 3m beats the S&P 500: when the normal odds said X%, how often did the stock beat the S&P 500?

| Predicted | Cases | Avg predicted | Actual |
| --- | --- | --- | --- |
| 40%-45% | 14,440 | 44.1% | 50.4% |
| 45%-50% | 205,832 | 48.1% | 45.1% |
| 50%-55% | 288,850 | 52.2% | 46.9% |
| 55%-60% | 61,282 | 56.5% | 49.7% |
| 60%-65% | 400 | 60.2% | 56.8% |


Volatility forecast: MAE 0.253 vs 0.283 for 'same as past year' and 0.279 for the typical ratio (corr 0.41, block win share 1.00 / 1.00): PASS.
