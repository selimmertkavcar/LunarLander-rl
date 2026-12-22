| # | Run | Method | Seed | Steps | Settings | Return (100 ep.) | Success (%) | Crash (%) | Best curve point |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `01_qlearning_6bins_100k_smoke` | qlearning | 0 | 100,000 | 6 bins | -193.6 | 1 | 98 | -96 |
| 2 | `02_dqn_30k_smoke` | dqn | 0 | 30,000 | learning_starts=2000 | -41.7 | 1 | 2 | -8 |
| 3 | `03_qlearning_6bins_2M` | qlearning | 0 | 2,000,000 | 6 bins | -30.1 | 10 | 58 | 54 |
| 4 | `04_dqn_500k` | dqn | 0 | 500,000 | – | 264.7 | 93 | 0 | 280 |
| 5 | `05_qlearning_4bins_2M` | qlearning | 0 | 2,000,000 | 4 bins | 4.7 | 4 | 71 | 78 |
| 6 | `06_qlearning_5bins_2M` | qlearning | 0 | 2,000,000 | 5 bins | 50.3 | 23 | 59 | 188 |
| 7 | `07_qlearning_5bins_2M_seed1` | qlearning | 1 | 2,000,000 | 5 bins | 114.0 | 43 | 42 | 176 |
| 8 | `08_qlearning_5bins_5M` | qlearning | 0 | 5,000,000 | 5 bins | 138.4 | 53 | 37 | 220 |
| 9 | `09_linear_alpha1e-4_1M` | linear | 0 | 1,000,000 | alpha=0.0001 | -195.2 | 1 | 99 | -106 |
| 10 | `10_linear_alpha1e-3_1M` | linear | 0 | 1,000,000 | alpha=0.001 | -43.4 | 0 | 100 | 173 |
| 11 | `11_qlearning_explfunc_k10_2M` | qlearning | 0 | 2,000,000 | 5 bins, exploration function c=10 | 113.7 | 48 | 35 | 107 |
| 12 | `12_qlearning_explfunc_k50_2M` | qlearning | 0 | 2,000,000 | 5 bins, exploration function c=50 | 68.4 | 38 | 57 | 101 |
| 13 | `13_dqn_ground_legs1_p0.3` | dqn | 10 | 500,000 | ground-engine penalty 0.3, legs down >= 1 | 265.0 | 97 | 2 | 289 |
| 14 | `14_dqn_ground_legs1_p1.0` | dqn | 10 | 500,000 | ground-engine penalty 1, legs down >= 1 | 265.8 | 95 | 3 | 286 |
| 15 | `15_dqn_ground_legs2_p0.3` | dqn | 10 | 500,000 | ground-engine penalty 0.3, legs down >= 2 | 257.1 | 88 | 5 | 287 |
| 16 | `16_dqn_ground_legs2_p1.0` | dqn | 10 | 500,000 | ground-engine penalty 1, legs down >= 2 | 265.5 | 93 | 0 | 278 |
