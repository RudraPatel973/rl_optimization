# Phase II results (numbers only; generated from results/summary_table.csv)


## Held-out 2022 weekdays (20 days, seeds 100223-100242)

| Controller | Reward | Profit EUR/day | Unmet % | Headroom captured % | Runs |
|---|---|---|---|---|---|
| Charge fast | -24.9 | -23.30 | 0.01 | 0 | 1 |
| Charge late | -3234.6 | -20.48 | 32.14 | 42 | 1 |
| Phase I DQN (orig ckpt) | -26.8 | -22.47 | 0.04 | 12 | 1 |
| raw (single-day) | -108.1 ± 59.0 | -22.84 ± 0.95 | 0.85 | 7 | 5 |
| norm+feat (single-day) | -219.0 ± 103.6 | -23.86 ± 0.97 | 1.95 | -8 | 5 |
| raw (multi-day) | -134.1 ± 140.1 | -22.94 ± 0.25 | 1.11 | 5 | 5 |
| norm (multi-day) | -139.3 ± 58.0 | -22.94 ± 0.34 | 1.16 | 5 | 5 |
| raw+feat (multi-day) | -101.1 ± 55.0 | -22.87 ± 0.53 | 0.78 | 6 | 5 |
| norm+feat (multi-day) | -104.2 ± 38.8 | -21.95 ± 0.54 | 0.82 | 20 | 5 |
| raw (multi-day) + shield | -24.7 ± 0.3 | -22.77 ± 0.18 | 0.02 | 8 | 5 |
| norm (multi-day) + shield | -38.8 ± 11.0 | -22.85 ± 0.18 | 0.16 | 7 | 5 |
| raw+feat (multi-day) + shield | -37.0 ± 9.3 | -22.00 ± 0.25 | 0.15 | 19 | 5 |
| norm+feat (multi-day) + shield | -31.9 ± 7.0 | -21.56 ± 0.41 | 0.10 | 26 | 5 |
| Rule policy (4 params) | -18.7 ± 0.1 | -16.99 ± 0.04 | 0.02 | 94 | 3 |
| Oracle (perfect foresight) | -18.1 | -16.59 | 0.01 | 100 | 1 |

## 2023 weekdays (30 days spread over the year, seeds 100223-100252)

| Controller | Reward | Profit EUR/day | Unmet % | Headroom captured % | Runs |
|---|---|---|---|---|---|
| Charge fast | -9.0 | -7.92 | 0.01 | 0 | 1 |
| Charge late | -3390.2 | -8.40 | 33.01 | -13 | 1 |
| Phase I DQN (orig ckpt) | -271.9 | -8.14 | 2.58 | -6 | 1 |
| raw (single-day) | -528.5 ± 280.2 | -8.20 ± 0.59 | 5.08 | -8 | 5 |
| norm+feat (single-day) | -77.3 ± 32.7 | -8.34 ± 0.40 | 0.67 | -11 | 5 |
| raw (multi-day) | -42.7 ± 41.1 | -7.92 ± 0.13 | 0.34 | 0 | 5 |
| norm (multi-day) | -53.2 ± 15.4 | -7.95 ± 0.89 | 0.44 | -1 | 5 |
| raw+feat (multi-day) | -74.6 ± 25.7 | -7.96 ± 0.33 | 0.65 | -1 | 5 |
| norm+feat (multi-day) | -67.5 ± 31.7 | -7.46 ± 0.53 | 0.59 | 13 | 5 |
| raw (multi-day) + shield | -8.6 ± 0.1 | -7.61 ± 0.12 | 0.01 | 9 | 5 |
| norm (multi-day) + shield | -10.0 ± 2.0 | -7.48 ± 0.32 | 0.02 | 12 | 5 |
| raw+feat (multi-day) + shield | -11.1 ± 4.1 | -7.37 ± 0.32 | 0.04 | 15 | 5 |
| norm+feat (multi-day) + shield | -12.2 ± 3.6 | -6.89 ± 0.22 | 0.05 | 29 | 5 |
| Rule policy (4 params) | -7.3 ± 0.1 | -6.17 ± 0.07 | 0.01 | 48 | 3 |
| Oracle (perfect foresight) | -5.3 | -4.30 | 0.01 | 100 | 1 |
