
# IDAMP - Data Preprocessing Module

## Overview

This module provides a reusable data preprocessing pipeline for machine learning datasets.

It accepts a pandas DataFrame and returns:

- X_train
- X_test
- y_train
- y_test

## Features

1. Duplicate removal
2. Missing-value imputation
   - Median imputation for numerical features
   - Most-frequent imputation for categorical features
3. Outlier detection and handling using IQR
4. Optional noise detection using Robust Z-Score
5. Skewness detection
6. Yeo-Johnson transformation for skewed numerical features
7. Numerical feature scaling
8. Categorical feature encoding using One-Hot Encoding
9. Optional custom feature engineering
10. Train-test splitting

All learned preprocessing operations are fitted on training data and then applied to testing data to reduce data leakage.

## Folder Structure

```text
My_Preprocessing/
│
├── __init__.py
├── preprocessing.py
├── visualization.py
├── test_preprocessing.py
├── heart.csv
└── README.md
```

Note: visualization.py is developed separately.

## Requirements

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Basic Usage

Import the module:

```python
import pandas as pd
from My_Preprocessing import DataPreprocessor
```

Load the dataset:

```python
df = pd.read_csv("heart.csv")
```

Create the preprocessing object:

```python
processor = DataPreprocessor(
    target_column="HeartDisease",
    test_size=0.2,
    random_state=42
)
```

Run preprocessing:

```python
X_train, X_test, y_train, y_test = processor.preprocess(df)
```

## Configuration Options

The DataPreprocessor class supports the following parameters:

| Parameter | Default | Description |
|---|---|---|
| target_column | Required | Name of the target column |
| test_size | 0.2 | Testing dataset proportion |
| random_state | 42 | Reproducible splitting |
| outlier_method | "clip" | "clip", "iqr", or "none" |
| noise_method | "none" | "none" or "robust_zscore" |
| noise_threshold | 3.5 | Robust Z-Score threshold |
| noise_action | "impute" | "impute" or "clip" |
| scaling | True | Enable numerical scaling |
| skew_threshold | 0.75 | Threshold for skewness detection |
| feature_engineering_fn | None | Optional custom feature function |
| stratify | "auto" | "auto", True, or False |

## Noise Handling Example

```python
processor = DataPreprocessor(
    target_column="HeartDisease",
    noise_method="robust_zscore",
    noise_threshold=3.5,
    noise_action="impute"
)
```

Noise handling is optional. Statistical detection does not guarantee that a value is erroneous.

## Custom Feature Engineering Example

```python
def add_features(df):
    df = df.copy()
    df["Age_Squared"] = df["Age"] ** 2
    return df

processor = DataPreprocessor(
    target_column="HeartDisease",
    feature_engineering_fn=add_features
)
```

Custom feature functions should preserve row order and must not use information learned from the complete dataset. Learned feature-engineering statistics should be fitted on training data only.

## Output

The preprocessing pipeline returns:

```python
X_train, X_test, y_train, y_test
```

- X_train: Preprocessed training features
- X_test: Preprocessed testing features
- y_train: Training target values
- y_test: Testing target values

Both X_train and X_test are returned as pandas DataFrames with transformed feature names.

## Important Notes

- Rows with missing target values are removed; target values are not imputed.
- Exact duplicate rows are removed before splitting.
- Imputers, encoders, scalers, transformations, and statistical boundaries are fitted on training data only.
- Outliers are not necessarily incorrect observations.
- Noise handling should be enabled only when appropriate for the dataset.
- Visualization is maintained as a separate module.
