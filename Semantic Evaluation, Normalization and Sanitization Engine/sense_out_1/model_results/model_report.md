# Model comparison

- Target: `Life expectancy `
- Train rows: 2,342, test rows: 586, features: 684
- TabPFN device: mps; XGBoost: CPU

| model | R2 | RMSE | MAE | MedianAE | MAPE_% | RMSE_better_than_baseline_% | fit_seconds | predict_seconds | train_rows_used |
|---|---|---|---|---|---|---|---|---|---|
| Baseline_mean | -0.001663 | 9.308 | 7.677 | 6.251 | 11.88 | 0 | 0 | 0 | 2342 |
| XGBoost | 0.971 | 1.585 | 0.9715 | 0.5507 | 1.448 | 82.97 | 17 | 0.01275 | 2342 |
| TabPFN-3.5-Fast | 0.9787 | 1.357 | 0.6701 | 0.2429 | 1.002 | 85.42 | 1.401 | 165 | 2342 |

## Verdict

TabPFN-3.5-Fast has lower RMSE than XGBoost by 14.41% (MAE gap +31.02%). R2: 0.9787 vs 0.9710. 95% bootstrap interval of the RMSE gap: [0.1196, 0.3595], so the lead is consistent on this test set.