Screened 11 inputs x 4 outcome/horizon pairs = 44 tests on 500 served tickers (600,000 training rows sampled, 436,303 validation rows). Keep rule: validation log loss improves, block-bootstrap win share >= 0.975, and the placebo does not also pass. With no real signal about 1.1 tests would pass by luck.

| Input | Test | Weight | Log-loss gain (x1e4) | Win share | Pass | Placebo gain (x1e4) | Placebo win | Placebo pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mom_12_1 | up_1m | -0.031 | 8.64 | 0.990 | **yes** | 0.47 | 0.962 | no |
| mom_12_1 | up_3m | -0.061 | 37.58 | 0.998 | **yes** | 1.65 | 1.000 | yes |
| mom_12_1 | beat_1m | -0.014 | 1.57 | 0.908 | no | 4.65 | 0.996 | yes |
| mom_12_1 | beat_3m | -0.041 | 12.42 | 0.976 | **yes** | 17.39 | 1.000 | yes |
| rev_5y_1y | up_1m | -0.045 | 3.15 | 0.712 | no | 0.17 | 0.586 | no |
| rev_5y_1y | up_3m | -0.090 | 6.20 | 0.678 | no | -0.12 | 0.416 | no |
| rev_5y_1y | beat_1m | +0.003 | 0.28 | 0.918 | no | 6.00 | 0.812 | no |
| rev_5y_1y | beat_3m | -0.018 | -2.50 | 0.088 | no | 11.02 | 0.728 | no |
| log_sigma | up_1m | +0.007 | 3.13 | 0.986 | **yes** | -4.30 | 0.360 | no |
| log_sigma | up_3m | +0.034 | 24.84 | 0.990 | **yes** | -15.49 | 0.266 | no |
| log_sigma | beat_1m | +0.015 | 0.70 | 0.704 | no | 4.63 | 0.970 | no |
| log_sigma | beat_3m | +0.041 | 6.99 | 0.830 | no | 11.94 | 0.950 | no |
| spy_trend | up_1m | -0.067 | 44.63 | 0.996 | **yes** | -17.17 | 0.176 | no |
| spy_trend | up_3m | -0.068 | 75.45 | 1.000 | **yes** | -63.84 | 0.020 | no |
| spy_trend | beat_1m | +0.004 | -0.58 | 0.024 | no | -1.72 | 0.062 | no |
| spy_trend | beat_3m | +0.007 | -2.30 | 0.016 | no | -0.55 | 0.042 | no |
| vix | up_1m | +0.057 | 32.58 | 1.000 | **yes** | -1.73 | 0.360 | no |
| vix | up_3m | +0.064 | 70.54 | 1.000 | **yes** | -21.52 | 0.104 | no |
| vix | beat_1m | -0.012 | -0.18 | 0.390 | no | 1.66 | 0.998 | yes |
| vix | beat_3m | -0.004 | -0.10 | 0.356 | no | 5.49 | 0.998 | yes |
| term_spread | up_1m | +0.004 | 0.28 | 0.516 | no | -2.18 | 0.390 | no |
| term_spread | up_3m | +0.029 | 5.30 | 0.642 | no | 7.21 | 0.582 | no |
| term_spread | beat_1m | +0.010 | 2.45 | 0.988 | **yes** | 0.38 | 0.796 | no |
| term_spread | beat_3m | +0.023 | 8.88 | 0.950 | no | 0.64 | 0.680 | no |
| credit_spread | up_1m | +0.003 | 1.36 | 0.954 | no | -1.34 | 0.262 | no |
| credit_spread | up_3m | +0.019 | 11.84 | 0.976 | **yes** | -12.29 | 0.060 | no |
| credit_spread | beat_1m | -0.005 | -0.65 | 0.022 | no | -0.16 | 0.322 | no |
| credit_spread | beat_3m | -0.013 | -2.88 | 0.024 | no | -1.71 | 0.086 | no |
| small_vs_large | up_1m | -0.047 | -11.63 | 0.290 | no | -2.03 | 0.504 | no |
| small_vs_large | up_3m | -0.033 | -0.65 | 0.412 | no | -36.41 | 0.326 | no |
| small_vs_large | beat_1m | -0.016 | -3.03 | 0.188 | no | -9.49 | 0.002 | no |
| small_vs_large | beat_3m | -0.015 | -3.10 | 0.322 | no | -26.98 | 0.002 | no |
| dollar_12m | up_1m | -0.017 | -1.22 | 0.342 | no | -3.01 | 0.498 | no |
| dollar_12m | up_3m | +0.019 | -2.42 | 0.236 | no | -5.58 | 0.494 | no |
| dollar_12m | beat_1m | -0.012 | -0.37 | 0.260 | no | 3.85 | 0.994 | yes |
| dollar_12m | beat_3m | -0.028 | -1.16 | 0.364 | no | 3.51 | 0.898 | no |
| oil_12m | up_1m | -0.025 | 11.25 | 0.936 | no | -0.55 | 0.540 | no |
| oil_12m | up_3m | -0.092 | 73.31 | 0.996 | **yes** | 4.99 | 0.578 | no |
| oil_12m | beat_1m | +0.016 | -1.19 | 0.236 | no | 4.97 | 0.964 | no |
| oil_12m | beat_3m | +0.038 | -10.19 | 0.170 | no | 8.11 | 0.900 | no |
| gold_12m | up_1m | -0.037 | -7.89 | 0.134 | no | -90.49 | 0.160 | no |
| gold_12m | up_3m | -0.082 | -33.24 | 0.090 | no | -113.26 | 0.192 | no |
| gold_12m | beat_1m | -0.006 | 0.49 | 0.872 | no | 4.01 | 0.856 | no |
| gold_12m | beat_3m | +0.003 | -0.32 | 0.230 | no | 2.28 | 0.880 | no |

Passed alone (placebo failed): up ['mom_12_1', 'log_sigma', 'spy_trend', 'vix', 'credit_spread', 'oil_12m']; beat ['term_spread'].
Kept after the joint leave-one-out check: up ['mom_12_1', 'log_sigma', 'spy_trend', 'vix', 'credit_spread', 'oil_12m']; beat ['term_spread'].
Placebos that passed: ['dollar_12m/beat_1m', 'mom_12_1/beat_1m', 'mom_12_1/beat_3m', 'mom_12_1/up_3m', 'vix/beat_1m', 'vix/beat_3m'].
