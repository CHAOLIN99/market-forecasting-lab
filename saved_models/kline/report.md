# K-line up/down model: test report

Created 2026-12-05T15:38:17+00:00. 181 tickers. Train through 2017-12-31, validation through 2021-12-31, test from then to 2026-12-04.

| Horizon | Test windows | Brier model | Brier normal odds | Brier logistic | Log loss model | Log loss normal | ECE | AUC | Win share (months) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1w | 222,811 | 0.24995 | 0.24995 | 0.24964 | 0.69309 | 0.69309 | 0.0266 | 0.498 | 0.00 | fail |
| 1m | 219,915 | 0.25180 | 0.25180 | 0.25008 | 0.69715 | 0.69715 | 0.0532 | 0.487 | 0.00 | fail |
| 3m | 212,313 | 0.25273 | 0.25273 | 0.25059 | 0.70132 | 0.70132 | 0.0786 | 0.493 | 0.00 | fail |

Gate: lower Brier and log loss than the normal odds, ECE <= 0.03, and better in >= 97.5% of block-bootstrap resamples (blocks of {'1w': 1, '1m': 3, '3m': 6} months per horizon).

## 1w: when the model said X%, how often was the stock up?

| Predicted | Cases | Avg predicted | Actually up |
| --- | --- | --- | --- |
| 45%-50% | 2,901 | 49.3% | 53.3% |
| 50%-55% | 84,037 | 53.4% | 53.5% |
| 55%-60% | 128,779 | 56.7% | 53.2% |
| 60%-65% | 7,094 | 61.0% | 53.9% |

Likely-range (10th-90th percentile) coverage on test: 79.3% (target 80%).

## 1m: when the model said X%, how often was the stock up?

| Predicted | Cases | Avg predicted | Actually up |
| --- | --- | --- | --- |
| 40%-45% | 284 | 43.7% | 59.2% |
| 45%-50% | 3,949 | 48.8% | 56.4% |
| 50%-55% | 29,657 | 52.9% | 54.5% |
| 55%-60% | 94,557 | 57.8% | 56.5% |
| 60%-65% | 75,720 | 62.0% | 52.9% |
| 65%-100% | 15,748 | 66.8% | 54.9% |

Likely-range (10th-90th percentile) coverage on test: 79.9% (target 80%).

## 3m: when the model said X%, how often was the stock up?

| Predicted | Cases | Avg predicted | Actually up |
| --- | --- | --- | --- |
| 0%-40% | 61 | 39.6% | 98.4% |
| 40%-45% | 466 | 43.4% | 55.6% |
| 45%-50% | 3,917 | 48.2% | 59.3% |
| 50%-55% | 15,198 | 52.9% | 56.7% |
| 55%-60% | 35,156 | 57.8% | 59.2% |
| 60%-65% | 56,405 | 62.6% | 57.8% |
| 65%-100% | 101,110 | 70.1% | 58.0% |

Likely-range (10th-90th percentile) coverage on test: 81.3% (target 80%).

Volatility forecast: MAE 0.237 vs 0.281 for 'same as past year' and 0.276 for the typical ratio (corr 0.47, win share 1.00): PASS.
