# Model comparison

- Target: `Literacy`
- Train rows: 488, test rows: 122, features: 489
- TabPFN device: mps; XGBoost: CPU

| model | R2 | RMSE | MAE | MedianAE | MAPE_% | RMSE_better_than_baseline_% | fit_seconds | predict_seconds | train_rows_used |
|---|---|---|---|---|---|---|---|---|---|
| Baseline_mean | -0.008361 | 10.43 | 8.509 | 7.476 | 12.51 | 0 | 0 | 0 | 488 |
| XGBoost | 0.4606 | 7.625 | 5.953 | 4.825 | 8.922 | 26.86 | 1.699 | 0.005977 | 488 |
| TabPFN-3.5-Fast | 0.5055 | 7.301 | 5.758 | 4.814 | 8.553 | 29.97 | 1.118 | 17.2 | 488 |

## Verdict

TabPFN-3.5-Fast has lower RMSE than XGBoost by 4.26% (MAE gap +3.26%). R2: 0.5055 vs 0.4606. 95% bootstrap interval of the RMSE gap: [-0.01932, 0.6991], so the two are too close to call on this test set.