
"""
Independent preprocessing module for IDAMP.

Features:
1. Duplicate removal
2. Missing-value imputation
3. Noise detection and handling
4. Outlier handling using IQR
5. Skewness detection and Yeo-Johnson transformation
6. Optional feature engineering
7. Categorical encoding
8. Numerical scaling
9. Train-test splitting

All learned preprocessing operations are fitted on training data
and then applied to test data to prevent data leakage.

Noise handling is configurable because unusual values may be
genuine observations rather than errors.
"""

import warnings

import numpy as np
import pandas as pd

from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype,
    is_integer_dtype
)

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    PowerTransformer,
    OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class DataPreprocessor:

    def __init__(
        self,
        target_column,
        test_size=0.2,
        random_state=42,
        outlier_method="clip",
        noise_method="none",
        noise_threshold=3.5,
        noise_action="impute",
        scaling=True,
        skew_threshold=0.75,
        feature_engineering_fn=None,
        stratify="auto"
    ):

        # Configuration
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.outlier_method = outlier_method.lower()
        self.noise_method = noise_method.lower()
        self.noise_threshold = noise_threshold
        self.noise_action = noise_action.lower()
        self.scaling = scaling
        self.skew_threshold = skew_threshold
        self.feature_engineering_fn = feature_engineering_fn
        self.stratify = stratify

        # Validate configuration
        if self.outlier_method not in {"clip", "iqr", "none"}:
            raise ValueError(
                "outlier_method must be 'clip', 'iqr', or 'none'."
            )

        if self.noise_method not in {"none", "robust_zscore"}:
            raise ValueError(
                "noise_method must be 'none' or 'robust_zscore'."
            )

        if self.noise_action not in {"impute", "clip"}:
            raise ValueError(
                "noise_action must be 'impute' or 'clip'."
            )

        if self.noise_threshold <= 0:
            raise ValueError("noise_threshold must be positive.")

        if self.skew_threshold < 0:
            raise ValueError("skew_threshold cannot be negative.")

        if stratify not in {"auto", True, False}:
            raise ValueError(
                "stratify must be 'auto', True, or False."
            )

        if feature_engineering_fn is not None and not callable(
            feature_engineering_fn
        ):
            raise TypeError(
                "feature_engineering_fn must be a callable function."
            )

        # Column information
        self.input_columns = []

        self.numeric_columns = []
        self.binary_numeric_columns = []
        self.continuous_numeric_columns = []
        self.categorical_columns = []

        self.skewed_columns = []
        self.regular_numeric_columns = []

        # Learned boundaries
        self.outlier_bounds = {}
        self.noise_bounds = {}
        self.noise_counts = {}

        # Preprocessing pipeline
        self.preprocessor = None

        self.fitted = False

    # --------------------------------------------------
    # 1. Validate DataFrame
    # --------------------------------------------------

    def _validate_dataframe(self, data, name="data"):

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"{name} must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(f"{name} cannot be empty.")

        if data.columns.duplicated().any():
            raise ValueError(
                f"{name} contains duplicate column names."
            )

    # --------------------------------------------------
    # 2. Remove duplicate rows
    # --------------------------------------------------

    def remove_duplicates(self, data):

        self._validate_dataframe(data)

        original_count = len(data)

        cleaned_data = data.drop_duplicates().copy()

        removed_count = original_count - len(cleaned_data)

        print(f"Duplicate rows removed: {removed_count}")

        return cleaned_data

    # --------------------------------------------------
    # 3. Optional feature engineering
    # --------------------------------------------------

    def feature_engineering(self, data):

        engineered_data = data.copy()

        # No automatic arbitrary features are created.
        # The user can provide a custom deterministic,
        # row-wise feature engineering function.

        if self.feature_engineering_fn is None:
            return engineered_data

        original_index = engineered_data.index.copy()

        engineered_data = self.feature_engineering_fn(
            engineered_data.copy()
        )

        if not isinstance(engineered_data, pd.DataFrame):
            raise TypeError(
                "Feature engineering function must return "
                "a pandas DataFrame."
            )

        if len(engineered_data) != len(original_index):
            raise ValueError(
                "Feature engineering must not add or remove rows."
            )

        if not engineered_data.index.equals(original_index):
            raise ValueError(
                "Feature engineering must preserve the original index."
            )

        if engineered_data.columns.duplicated().any():
            raise ValueError(
                "Feature engineering created duplicate column names."
            )

        return engineered_data.copy()

    # --------------------------------------------------
    # 4. Clean invalid infinite values
    # --------------------------------------------------

    def _clean_non_finite_values(self, data):

        cleaned_data = data.copy()

        cleaned_data = cleaned_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return cleaned_data

    # --------------------------------------------------
    # 5. Identify numerical and categorical columns
    # --------------------------------------------------

    def _identify_column_types(self, data):

        self.numeric_columns = [
            column
            for column in data.columns
            if is_numeric_dtype(data[column])
            and not is_bool_dtype(data[column])
        ]

        self.categorical_columns = [
            column
            for column in data.columns
            if column not in self.numeric_columns
        ]

        # Binary and constant numerical columns should
        # not undergo outlier clipping or skewness transformation.

        self.binary_numeric_columns = [
            column
            for column in self.numeric_columns
            if data[column].nunique(dropna=True) <= 2
        ]

        self.continuous_numeric_columns = [
            column
            for column in self.numeric_columns
            if column not in self.binary_numeric_columns
        ]

        return self

    # --------------------------------------------------
    # 6. Normalize categorical values
    # --------------------------------------------------

    def _normalize_categorical_values(self, data):

        cleaned_data = data.copy()

        for column in self.categorical_columns:

            cleaned_data[column] = cleaned_data[column].map(
                lambda value: (
                    np.nan if pd.isna(value) else str(value)
                )
            )

        return cleaned_data

    # --------------------------------------------------
    # 7. Fit noise detection boundaries on training data
    # --------------------------------------------------

    def fit_noise_bounds(self, data):

        self.noise_bounds = {}

        if self.noise_method == "none":
            return self

        for column in self.continuous_numeric_columns:

            values = data[column].dropna()

            if len(values) < 3:
                continue

            median = values.median()

            # Median Absolute Deviation (MAD)
            mad = np.median(
                np.abs(values.to_numpy() - median)
            )

            # If MAD is zero, robust Z-score is unreliable.
            # Skip this column instead of generating invalid bounds.
            if not np.isfinite(mad) or mad == 0:
                continue

            robust_sigma = 1.4826 * mad

            lower = median - self.noise_threshold * robust_sigma
            upper = median + self.noise_threshold * robust_sigma

            self.noise_bounds[column] = (lower, upper)

        return self

    # --------------------------------------------------
    # 8. Detect suspicious numerical values
    # --------------------------------------------------

    def detect_noise(self, data):

        noise_masks = {}

        if self.noise_method == "none":
            return pd.DataFrame(index=data.index)

        for column, (lower, upper) in self.noise_bounds.items():

            if column not in data.columns:
                continue

            noise_masks[column] = (
                (data[column] < lower)
                | (data[column] > upper)
            )

        return pd.DataFrame(
            noise_masks,
            index=data.index
        )

    # --------------------------------------------------
    # 9. Handle detected noise
    # --------------------------------------------------

    def handle_noise(self, data):

        cleaned_data = data.copy()

        noise_masks = self.detect_noise(cleaned_data)

        self.noise_counts = {
            column: int(noise_masks[column].sum())
            for column in noise_masks.columns
        }

        for column in noise_masks.columns:

            mask = noise_masks[column]

            lower, upper = self.noise_bounds[column]

            if self.noise_action == "impute":

                # Mark suspicious values as missing.
                # The numerical imputer will replace them later.
                cleaned_data.loc[mask, column] = np.nan

            elif self.noise_action == "clip":

                cleaned_data[column] = cleaned_data[column].clip(
                    lower=lower,
                    upper=upper
                )

        return cleaned_data

    # --------------------------------------------------
    # 10. Fit IQR outlier boundaries on training data
    # --------------------------------------------------

    def fit_outlier_bounds(self, data):

        self.outlier_bounds = {}

        if self.outlier_method == "none":
            return self

        for column in self.continuous_numeric_columns:

            values = data[column].dropna()

            if values.nunique() < 2:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            # Avoid clipping columns with zero IQR.
            if not np.isfinite(iqr) or iqr <= 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            self.outlier_bounds[column] = (lower, upper)

        return self

    # --------------------------------------------------
    # 11. Apply outlier handling
    # --------------------------------------------------

    def handle_outliers(self, data):

        cleaned_data = data.copy()

        if self.outlier_method == "none":
            return cleaned_data

        for column, (lower, upper) in self.outlier_bounds.items():

            if column in cleaned_data.columns:

                cleaned_data[column] = cleaned_data[column].clip(
                    lower=lower,
                    upper=upper
                )

        return cleaned_data

    # --------------------------------------------------
    # 12. Detect skewed numerical columns
    # --------------------------------------------------

    def detect_skewness(self, data):

        self.skewed_columns = []

        skew_values = data[
            self.continuous_numeric_columns
        ].skew()

        for column in self.continuous_numeric_columns:

            values = data[column].dropna()

            if len(values) < 3:
                continue

            if values.nunique() < 3:
                continue

            skew_value = skew_values[column]

            if (
                pd.notna(skew_value)
                and abs(skew_value) > self.skew_threshold
            ):
                self.skewed_columns.append(column)

        return skew_values

    # --------------------------------------------------
    # 13. Build preprocessing pipelines
    # --------------------------------------------------

    def _build_preprocessing_pipeline(self):

        transformers = []

        self.regular_numeric_columns = [
            column
            for column in self.continuous_numeric_columns
            if column not in self.skewed_columns
        ]

        # ----------------------------------------------
        # Skewed numerical features
        # ----------------------------------------------

        if self.skewed_columns:

            skewed_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                (
                    "power_transform",
                    PowerTransformer(
                        method="yeo-johnson",
                        standardize=False
                    )
                )
            ]

            if self.scaling:

                skewed_steps.append(
                    ("scaler", StandardScaler())
                )

            skewed_pipeline = Pipeline(skewed_steps)

            transformers.append(
                (
                    "skewed_numeric",
                    skewed_pipeline,
                    self.skewed_columns
                )
            )

        # ----------------------------------------------
        # Non-skewed numerical features
        # ----------------------------------------------

        if self.regular_numeric_columns:

            regular_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                )
            ]

            if self.scaling:

                regular_steps.append(
                    ("scaler", StandardScaler())
                )

            regular_pipeline = Pipeline(regular_steps)

            transformers.append(
                (
                    "numeric",
                    regular_pipeline,
                    self.regular_numeric_columns
                )
            )

        # ----------------------------------------------
        # Binary numerical features
        # ----------------------------------------------

        if self.binary_numeric_columns:

            binary_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True
                    )
                )
            ])

            transformers.append(
                (
                    "binary",
                    binary_pipeline,
                    self.binary_numeric_columns
                )
            )

        # ----------------------------------------------
        # Categorical features
        # ----------------------------------------------

        if self.categorical_columns:

            categorical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ])

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    self.categorical_columns
                )
            )

        if not transformers:

            raise ValueError(
                "No usable feature columns found for preprocessing."
            )

        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        return self

    # --------------------------------------------------
    # 14. Fit all preprocessing operations on training data
    # --------------------------------------------------

    def fit(self, X_train):

        self._validate_dataframe(X_train, "X_train")

        # Apply deterministic feature engineering.
        X_train = self.feature_engineering(X_train)

        X_train = self._clean_non_finite_values(X_train)

        if X_train.shape[1] == 0:
            raise ValueError("No feature columns available.")

        self.input_columns = X_train.columns.tolist()

        # Identify feature types.
        self._identify_column_types(X_train)

        # Convert categorical values consistently.
        X_train = self._normalize_categorical_values(X_train)

        # Learn noise boundaries from training data.
        self.fit_noise_bounds(X_train)

        # Mark suspicious values if noise handling is enabled.
        noise_adjusted = self.handle_noise(X_train)

        # Detect skewness using training data.
        self.detect_skewness(noise_adjusted)

        # Learn outlier boundaries using training data.
        self.fit_outlier_bounds(noise_adjusted)

        # Apply outlier handling.
        outlier_adjusted = self.handle_outliers(
            noise_adjusted
        )

        # Build numerical and categorical pipelines.
        self._build_preprocessing_pipeline()

        # Fit all imputers, transformers, encoders and scalers
        # using training data only.
        self.preprocessor.fit(outlier_adjusted)

        self.fitted = True

        return self

    # --------------------------------------------------
    # 15. Transform training or testing data
    # --------------------------------------------------

    def transform(self, X):

        if not self.fitted:
            raise RuntimeError(
                "Call fit() before transform()."
            )

        self._validate_dataframe(X, "X")

        # Apply exactly the same feature engineering.
        X = self.feature_engineering(X)

        X = self._clean_non_finite_values(X)

        missing_columns = [
            column
            for column in self.input_columns
            if column not in X.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing expected columns: {missing_columns}"
            )

        # Ignore additional columns that were not present during fit.
        X = X.loc[:, self.input_columns].copy()

        X = self._normalize_categorical_values(X)

        # Apply training-learned noise handling.
        X = self.handle_noise(X)

        # Apply training-learned outlier boundaries.
        X = self.handle_outliers(X)

        # Apply fitted preprocessing pipeline.
        transformed = self.preprocessor.transform(X)

        # Obtain transformed feature names.
        feature_names = (
            self.preprocessor.get_feature_names_out()
        )

        return pd.DataFrame(
            transformed,
            columns=feature_names,
            index=X.index
        )

    # --------------------------------------------------
    # 16. Determine whether stratification is appropriate
    # --------------------------------------------------

    def _get_stratify_target(self, y):

        if self.stratify is False:
            return None

        should_stratify = self.stratify is True

        if self.stratify == "auto":

            # Automatically consider common classification targets.
            if (
                not is_numeric_dtype(y)
                or is_bool_dtype(y)
            ):
                should_stratify = True

            elif is_integer_dtype(y) and y.nunique() <= 20:
                should_stratify = True

        if not should_stratify:
            return None

        counts = y.value_counts()

        n_classes = len(counts)
        n_samples = len(y)

        if isinstance(self.test_size, float):
            n_test = int(np.ceil(n_samples * self.test_size))
        else:
            n_test = int(self.test_size)

        n_train = n_samples - n_test

        feasible = (
            len(counts) > 1
            and counts.min() >= 2
            and n_test >= n_classes
            and n_train >= n_classes
        )

        if not feasible:

            if self.stratify is True:
                raise ValueError(
                    "Stratified splitting is not possible with "
                    "the current target distribution and test size."
                )

            warnings.warn(
                "Automatic stratification skipped because "
                "the target distribution is unsuitable."
            )

            return None

        return y

    # --------------------------------------------------
    # 17. Complete preprocessing workflow
    # --------------------------------------------------

    def preprocess(self, data):

        self._validate_dataframe(data)

        if self.target_column not in data.columns:

            raise ValueError(
                f"Target column '{self.target_column}' not found."
            )

        # Remove exact duplicate rows before splitting.
        data = self.remove_duplicates(data)

        # Separate features and target.
        X = data.drop(columns=[self.target_column])

        y = data[self.target_column].copy()

        # Treat infinite target values as missing.
        if is_numeric_dtype(y):
            y = y.replace([np.inf, -np.inf], np.nan)

        # Never impute target values.
        # Remove rows where the target is missing.
        valid_target = y.notna()

        X = X.loc[valid_target].copy()
        y = y.loc[valid_target].copy()

        if len(X) < 2:
            raise ValueError(
                "At least two valid target rows are required."
            )

        stratify_target = self._get_stratify_target(y)

        # Split before fitting learned preprocessing operations.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_target
        )

        # Fit on training data only.
        self.fit(X_train)

        # Apply the fitted preprocessing to both sets.
        X_train_processed = self.transform(X_train)

        X_test_processed = self.transform(X_test)

        return (
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )


# --------------------------------------------------
# 18. Convenient standalone function
# --------------------------------------------------

def preprocess_data(
    data,
    target_column,
    test_size=0.2,
    random_state=42,
    **kwargs
):

    processor = DataPreprocessor(
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
        **kwargs
    )

    return processor.preprocess(data)
