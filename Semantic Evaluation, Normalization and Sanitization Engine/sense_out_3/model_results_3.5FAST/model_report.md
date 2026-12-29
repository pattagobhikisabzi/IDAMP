# Model comparison

- Target: `price`
- Train rows: 240,122, test rows: 60,031, features: 31
- TabPFN device: mps; XGBoost: CPU

| model | R2 | RMSE | MAE | MedianAE | MAPE_% | RMSE_better_than_baseline_% | fit_seconds | predict_seconds | train_rows_used |
|---|---|---|---|---|---|---|---|---|---|
| Baseline_mean | -5.742e-08 | 2.27e+04 | 1.977e+04 | 1.639e+04 | 238.2 | 0 | 0 | 0 | 2.401e+05 |
| XGBoost | 0.9866 | 2625 | 1382 | 651.2 | 10.37 | 88.44 | 76.42 | 0.6892 | 2.401e+05 |
| TabPFN-3.5-Fast | 0.9725 | 3766 | 1899 | 759 | 13.01 | 83.41 | 0.5874 | 1935 | 1e+04 |

## Verdict

XGBoost has lower RMSE than TabPFN-3.5-Fast by 30.29% (MAE gap +27.20%). R2: 0.9866 vs 0.9725. 95% bootstrap interval of the RMSE gap: [1095, 1187], so the lead is consistent on this test set.