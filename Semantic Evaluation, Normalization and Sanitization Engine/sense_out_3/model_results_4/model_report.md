# Model comparison

- Target: `price`
- Train rows: 240,122, test rows: 60,031, features: 31
- TabPFN device: mps; XGBoost: CPU

| model | R2 | RMSE | MAE | MedianAE | MAPE_% | RMSE_better_than_baseline_% | fit_seconds | predict_seconds | train_rows_used |
|---|---|---|---|---|---|---|---|---|---|
| Baseline_mean | -5.742e-08 | 2.27e+04 | 1.977e+04 | 1.639e+04 | 238.2 | 0 | 0 | 0 | 2.401e+05 |
| XGBoost | 0.9866 | 2625 | 1382 | 651.2 | 10.37 | 88.44 | 61.08 | 0.502 | 2.401e+05 |
| TabPFN-4 (all rows) | 0.9913 | 2113 | 779.4 | 84.16 | 4.724 | 90.69 | 8.646 | 17.05 | 2.401e+05 |

## Verdict

TabPFN-4 (all rows) has lower RMSE than XGBoost by 19.50% (MAE gap +43.61%). R2: 0.9913 vs 0.9866. 95% bootstrap interval of the RMSE gap: [485.2, 539.2], so the lead is consistent on this test set.