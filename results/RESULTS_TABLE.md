# Phase II results (numbers only; generated from results/summary_table.csv)


## Held-out 2022 weekdays (20 days, seeds 9000223-9000242)

| Controller | Reward | Profit EUR/day | Unmet % | Headroom captured % | Runs |
|---|---|---|---|---|---|
| Charge fast | -23.7 | -23.50 | 0.00 | 0 | 1 |
| Charge late | -3544.5 | -20.53 | 33.98 | 41 | 1 |
| Oracle (perfect foresight) | -16.3 | -16.20 | 0.00 | 100 | 1 |
| Phase I DQN (orig ckpt) | -98.0 | -22.49 | 0.73 | 14 | 1 |
| Rule policy (4 params) | -16.9 ± 0.0 | -16.77 ± 0.04 | 0.00 | 92 | 3 |
| norm (multi-day) | -85.6 ± 59.2 | -23.00 ± 0.49 | 0.60 | 7 | 5 |
| norm (multi-day) + shield | -32.9 ± 15.3 | -22.62 ± 0.33 | 0.10 | 12 | 5 |
| norm+feat (multi-day) | -84.8 ± 56.6 | -22.47 ± 0.71 | 0.60 | 14 | 5 |
| norm+feat (multi-day) + shield | -33.8 ± 8.9 | -21.89 ± 0.58 | 0.12 | 22 | 5 |
| norm+feat (single-day) | -212.7 ± 105.3 | -24.49 ± 1.54 | 1.81 | -14 | 5 |
| raw (multi-day) | -97.1 ± 96.5 | -22.96 ± 0.57 | 0.71 | 7 | 5 |
| raw (multi-day) + shield | -23.0 ± 0.4 | -22.85 ± 0.41 | 0.00 | 9 | 5 |
| raw (single-day) | -172.7 ± 167.1 | -22.69 ± 0.79 | 1.45 | 11 | 5 |
| raw+feat (multi-day) | -89.5 ± 31.1 | -22.85 ± 0.48 | 0.64 | 9 | 5 |
| raw+feat (multi-day) + shield | -24.0 ± 2.0 | -22.06 ± 0.56 | 0.02 | 20 | 5 |

## 2023 weekdays (30 days, seeds 9000223-9000252)

| Controller | Reward | Profit EUR/day | Unmet % | Headroom captured % | Runs |
|---|---|---|---|---|---|
| Charge fast | -7.9 | -7.77 | 0.00 | 0 | 1 |
| Charge late | -3430.3 | -8.05 | 33.79 | -8 | 1 |
| Oracle (perfect foresight) | -4.3 | -4.16 | 0.00 | 100 | 1 |
| Phase I DQN (orig ckpt) | -448.2 | -7.47 | 4.35 | 8 | 1 |
| Rule policy (4 params) | -6.0 ± 0.1 | -5.80 ± 0.04 | 0.00 | 55 | 3 |
| norm (multi-day) | -107.1 ± 125.2 | -8.07 ± 0.31 | 0.98 | -8 | 5 |
| norm (multi-day) + shield | -10.2 ± 4.0 | -7.71 ± 0.07 | 0.02 | 2 | 5 |
| norm+feat (multi-day) | -55.1 ± 35.4 | -7.59 ± 0.36 | 0.47 | 5 | 5 |
| norm+feat (multi-day) + shield | -8.3 ± 1.1 | -7.08 ± 0.11 | 0.01 | 19 | 5 |
| norm+feat (single-day) | -72.4 ± 22.6 | -7.80 ± 0.30 | 0.64 | -1 | 5 |
| raw (multi-day) | -54.3 ± 26.9 | -7.55 ± 0.26 | 0.46 | 6 | 5 |
| raw (multi-day) + shield | -10.1 ± 4.3 | -7.46 ± 0.24 | 0.03 | 9 | 5 |
| raw (single-day) | -645.4 ± 274.3 | -7.94 ± 0.41 | 6.29 | -5 | 5 |
| raw+feat (multi-day) | -155.9 ± 109.5 | -7.95 ± 0.32 | 1.46 | -5 | 5 |
| raw+feat (multi-day) + shield | -9.3 ± 1.8 | -7.30 ± 0.23 | 0.02 | 13 | 5 |

Seeds 9000223+i are disjoint from all training/validation seeds. Previous results (seeds 100223+i) are in v1_seeds100223/.
