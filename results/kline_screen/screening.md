Screened 11 inputs x 4 outcome/horizon pairs = 44 tests on 500 served tickers (1,434,997 training rows, 435,368 validation rows). Keep rule: validation log loss improves, block-bootstrap win share >= 0.975, and the placebo does not also pass. With no real signal about 1.1 tests would pass by luck.

| Input | Test | Weight | Log-loss gain (x1e4) | Win share | Pass | Placebo gain (x1e4) | Placebo win | Placebo pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mom_12_1 | up_1m | -0.031 | 8.67 | 0.990 | **yes** | 0.60 | 0.962 | no |
| mom_12_1 | up_3m | -0.062 | 38.28 | 0.998 | **yes** | 2.02 | 1.000 | yes |
| mom_12_1 | beat_1m | -0.013 | 1.54 | 0.908 | no | 4.59 | 0.996 | yes |
| mom_12_1 | beat_3m | -0.040 | 12.17 | 0.978 | **yes** | 17.37 | 1.000 | yes |
| rev_5y_1y | up_1m | -0.045 | 3.09 | 0.704 | no | 0.19 | 0.582 | no |
| rev_5y_1y | up_3m | -0.094 | 6.31 | 0.674 | no | -0.15 | 0.418 | no |
| rev_5y_1y | beat_1m | +0.000 | 0.05 | 0.920 | no | 6.10 | 0.832 | no |
| rev_5y_1y | beat_3m | -0.020 | -2.86 | 0.090 | no | 10.89 | 0.726 | no |
| log_sigma | up_1m | +0.007 | 2.85 | 0.986 | **yes** | -4.43 | 0.360 | no |
| log_sigma | up_3m | +0.037 | 26.91 | 0.990 | **yes** | -14.94 | 0.266 | no |
| log_sigma | beat_1m | +0.015 | 0.69 | 0.696 | no | 4.32 | 0.970 | no |
| log_sigma | beat_3m | +0.041 | 7.13 | 0.830 | no | 12.34 | 0.950 | no |
| spy_trend | up_1m | -0.067 | 44.20 | 0.996 | **yes** | -17.53 | 0.174 | no |
| spy_trend | up_3m | -0.068 | 75.48 | 1.000 | **yes** | -65.13 | 0.018 | no |
| spy_trend | beat_1m | +0.004 | -0.70 | 0.024 | no | -1.58 | 0.066 | no |
| spy_trend | beat_3m | +0.008 | -2.34 | 0.016 | no | -0.68 | 0.042 | no |
| vix | up_1m | +0.058 | 33.21 | 1.000 | **yes** | -1.85 | 0.354 | no |
| vix | up_3m | +0.065 | 71.06 | 1.000 | **yes** | -21.39 | 0.104 | no |
| vix | beat_1m | -0.010 | -0.13 | 0.412 | no | 1.52 | 0.998 | yes |
| vix | beat_3m | -0.004 | -0.09 | 0.356 | no | 5.77 | 0.998 | yes |
| term_spread | up_1m | +0.006 | 0.48 | 0.506 | no | -2.31 | 0.390 | no |
| term_spread | up_3m | +0.032 | 5.77 | 0.638 | no | 7.30 | 0.582 | no |
| term_spread | beat_1m | +0.010 | 2.59 | 0.988 | **yes** | 0.48 | 0.792 | no |
| term_spread | beat_3m | +0.023 | 8.97 | 0.950 | no | 0.77 | 0.678 | no |
| credit_spread | up_1m | +0.002 | 0.67 | 0.954 | no | -1.42 | 0.252 | no |
| credit_spread | up_3m | +0.019 | 11.93 | 0.974 | no | -12.75 | 0.060 | no |
| credit_spread | beat_1m | -0.006 | -0.75 | 0.022 | no | -0.17 | 0.322 | no |
| credit_spread | beat_3m | -0.014 | -3.08 | 0.024 | no | -1.78 | 0.086 | no |
| small_vs_large | up_1m | -0.044 | -10.63 | 0.292 | no | -2.62 | 0.490 | no |
| small_vs_large | up_3m | -0.029 | -0.36 | 0.418 | no | -36.65 | 0.326 | no |
| small_vs_large | beat_1m | -0.014 | -2.61 | 0.198 | no | -9.79 | 0.002 | no |
| small_vs_large | beat_3m | -0.012 | -2.59 | 0.324 | no | -28.34 | 0.002 | no |
| dollar_12m | up_1m | -0.017 | -1.22 | 0.346 | no | -3.68 | 0.488 | no |
| dollar_12m | up_3m | +0.017 | -2.18 | 0.236 | no | -6.60 | 0.492 | no |
| dollar_12m | beat_1m | -0.012 | -0.40 | 0.258 | no | 3.98 | 0.994 | yes |
| dollar_12m | beat_3m | -0.030 | -1.20 | 0.362 | no | 3.49 | 0.898 | no |
| oil_12m | up_1m | -0.025 | 11.31 | 0.936 | no | -0.67 | 0.538 | no |
| oil_12m | up_3m | -0.093 | 73.77 | 0.996 | **yes** | 4.82 | 0.570 | no |
| oil_12m | beat_1m | +0.015 | -1.16 | 0.240 | no | 5.15 | 0.964 | no |
| oil_12m | beat_3m | +0.039 | -10.69 | 0.170 | no | 8.41 | 0.894 | no |
| gold_12m | up_1m | -0.038 | -8.15 | 0.136 | no | -92.61 | 0.156 | no |
| gold_12m | up_3m | -0.081 | -32.68 | 0.092 | no | -114.02 | 0.190 | no |
| gold_12m | beat_1m | -0.006 | 0.56 | 0.870 | no | 4.13 | 0.846 | no |
| gold_12m | beat_3m | +0.005 | -0.55 | 0.228 | no | 3.56 | 0.852 | no |

Passed alone (placebo failed): up ['mom_12_1', 'log_sigma', 'spy_trend', 'vix', 'oil_12m']; beat ['term_spread'].
Kept after the joint leave-one-out check: up ['mom_12_1', 'spy_trend', 'vix', 'oil_12m']; beat ['term_spread'].
Placebos that passed: ['dollar_12m/beat_1m', 'mom_12_1/beat_1m', 'mom_12_1/beat_3m', 'mom_12_1/up_3m', 'vix/beat_1m', 'vix/beat_3m'].
