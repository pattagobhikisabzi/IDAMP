import warnings

import numpy as np
import pandas as pd

from pandas.api.types import is_numeric_dtype, is_bool_dtype

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class DataPreprocessor:

    def __init__(
        self,
        test_size=0.2,
        random_state=42,
        scaling=True,
        scale=None,
        noise_method="none",
        noise_threshold=3.5,
        outlier_method="clip",
        outlier_factor=1.5,
        skew_threshold=0.75
    ):

        self.test_size = test_size
        self.random_state = random_state

        # Supports both scaling=True and scale=True.
        self.scaling = scaling if scale is None else scale

        self.noise_method = str(noise_method).lower()
        self.noise_threshold = noise_threshold

        self.outlier_method = str(outlier_method).lower()
        self.outlier_factor = outlier_factor

        self.skew_threshold = skew_threshold

        self.numeric_columns = []
        self.categorical_columns = []

        self.binary_numeric_columns = []
        self.continuous_numeric_columns = []

        self.skewed_numeric_columns = []
        self.regular_numeric_columns = []

        self.noise_bounds = {}
        self.outlier_bounds = {}

        self.preprocessor = None
        self.input_columns_ = []
        self.feature_names_out_ = []

        self.is_fitted = False

    # --------------------------------------------------
    # 1. DATAFRAME VALIDATION
    # --------------------------------------------------

    def _validate_dataframe(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Input DataFrame is empty.")

        if len(data.columns) == 0:
            raise ValueError("Input DataFrame has no columns.")

        return data.copy()

    # --------------------------------------------------
    # 2. REMOVE DUPLICATES
    # --------------------------------------------------

    def remove_duplicates(self, data):

        data = self._validate_dataframe(data)

        original_rows = len(data)

        data = data.drop_duplicates().reset_index(drop=True)

        removed_rows = original_rows - len(data)

        if removed_rows > 0:
            print(f"Removed {removed_rows} duplicate rows.")

        return data

    # --------------------------------------------------
    # 3. FEATURE ENGINEERING
    # --------------------------------------------------

    def feature_engineering(self, data):

        data = data.copy()

        # Add domain-specific engineered features here
        # when they are required by the dataset.

        return data

    # --------------------------------------------------
    # 4. CLEAN INFINITE VALUES
    # --------------------------------------------------

    def _clean_non_finite_values(self, data):

        data = data.copy()

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return data

    # --------------------------------------------------
    # 5. IDENTIFY COLUMN TYPES
    # --------------------------------------------------

    def _identify_column_types(self, data):

        # Identify numerical columns.
        self.numeric_columns = [
            column
            for column in data.columns
            if is_numeric_dtype(data[column])
            and not is_bool_dtype(data[column])
        ]

        # Identify categorical columns.
        self.categorical_columns = [
            column
            for column in data.columns
            if column not in self.numeric_columns
        ]

        # IMPORTANT:
        # Identify binary numerical columns.
        # These columns contain only 0 and/or 1
        # among their non-missing values.

        self.binary_numeric_columns = [
            column
            for column in self.numeric_columns
            if (
                data[column].nunique(dropna=True) > 0
                and set(
                    data[column].dropna().unique()
                ).issubset({0, 1})
            )
        ]

        # All remaining numerical columns are continuous.
        self.continuous_numeric_columns = [
            column
            for column in self.numeric_columns
            if column not in self.binary_numeric_columns
        ]

        return self

    # --------------------------------------------------
    # 6. NORMALIZE CATEGORICAL VALUES
    # --------------------------------------------------

    def _normalize_categorical_values(self, data):

        data = data.copy()

        for column in self.categorical_columns:

            data[column] = data[column].map(
                lambda value: value.strip()
                if isinstance(value, str)
                else value
            )

        return data

    # --------------------------------------------------
    # 7. NOISE DETECTION BOUNDS
    # --------------------------------------------------

    def fit_noise_bounds(self, data):

        self.noise_bounds = {}

        for column in self.continuous_numeric_columns:

            values = pd.to_numeric(
                data[column],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                continue

            median = values.median()

            mad = np.median(
                np.abs(values - median)
            )

            if mad == 0:
                continue

            robust_mad = 1.4826 * mad

            lower_bound = (
                median - self.noise_threshold * robust_mad
            )

            upper_bound = (
                median + self.noise_threshold * robust_mad
            )

            self.noise_bounds[column] = (
                lower_bound,
                upper_bound
            )

        return self

    # --------------------------------------------------
    # 8. DETECT NOISE
    # --------------------------------------------------

    def detect_noise(self, data):

        noise_mask = pd.DataFrame(
            False,
            index=data.index,
            columns=self.continuous_numeric_columns
        )

        for column, bounds in self.noise_bounds.items():

            lower_bound, upper_bound = bounds

            noise_mask[column] = (
                (data[column] < lower_bound)
                | (data[column] > upper_bound)
            )

        return noise_mask

    # --------------------------------------------------
    # 9. HANDLE NOISE
    # --------------------------------------------------

    def handle_noise(self, data):

        data = data.copy()

        if self.noise_method in ("none", "None"):
            return data

        if self.noise_method in ("clip", "robust_zscore"):

            for column, bounds in self.noise_bounds.items():

                lower_bound, upper_bound = bounds

                data[column] = data[column].clip(
                    lower=lower_bound,
                    upper=upper_bound
                )

        return data

    # --------------------------------------------------
    # 10. FIT OUTLIER BOUNDS
    # --------------------------------------------------

    def fit_outlier_bounds(self, data):

        self.outlier_bounds = {}

        for column in self.continuous_numeric_columns:

            values = pd.to_numeric(
                data[column],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                continue

            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)

            IQR = Q3 - Q1

            lower_bound = (
                Q1 - self.outlier_factor * IQR
            )

            upper_bound = (
                Q3 + self.outlier_factor * IQR
            )

            self.outlier_bounds[column] = (
                lower_bound,
                upper_bound
            )

        return self

    # --------------------------------------------------
    # 11. HANDLE OUTLIERS
    # --------------------------------------------------

    def handle_outliers(self, data):

        data = data.copy()

        if self.outlier_method == "none":
            return data

        if self.outlier_method in ("clip", "iqr"):

            for column, bounds in self.outlier_bounds.items():

                lower_bound, upper_bound = bounds

                data[column] = data[column].clip(
                    lower=lower_bound,
                    upper=upper_bound
                )

        return data

    # --------------------------------------------------
    # 12. DETECT SKEWNESS
    # --------------------------------------------------

    def detect_skewness(self, data):

        skewed_columns = []

        for column in self.continuous_numeric_columns:

            values = pd.to_numeric(
                data[column],
                errors="coerce"
            ).dropna()

            # Ignore empty and constant columns.
            if len(values) < 3 or values.nunique() <= 1:
                continue

            skew_value = values.skew()

            if (
                pd.notna(skew_value)
                and abs(skew_value) > self.skew_threshold
            ):
                skewed_columns.append(column)

        self.skewed_numeric_columns = skewed_columns

        return skewed_columns

    # --------------------------------------------------
    # 13. CREATE ONE-HOT ENCODER
    # --------------------------------------------------

    def _create_one_hot_encoder(self):

        # Compatibility with different scikit-learn versions.
        try:
            return OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

        except TypeError:
            return OneHotEncoder(
                handle_unknown="ignore",
                sparse=False
            )

    # --------------------------------------------------
    # 14. BUILD PREPROCESSING PIPELINE
    # --------------------------------------------------

    def _build_preprocessing_pipeline(self):

        transformers = []

        # ----------------------------------------------
        # Binary numerical features
        # ----------------------------------------------

        # Senior's requirement:
        # Missing values in binary numerical columns
        # must be replaced with 0.
        #
        # No scaling or skewness transformation is applied.

        if self.binary_numeric_columns:

            binary_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=0,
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
        # Skewed numerical features
        # ----------------------------------------------

        self.skewed_numeric_columns = [
            column
            for column in self.skewed_numeric_columns
            if column in self.continuous_numeric_columns
        ]

        if self.skewed_numeric_columns:

            skewed_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                (
                    "power_transformer",
                    PowerTransformer(
                        method="yeo-johnson",
                        standardize=False
                    )
                )
            ]

            if self.scaling:

                skewed_steps.append(
                    (
                        "scaler",
                        StandardScaler()
                    )
                )

            skewed_pipeline = Pipeline(skewed_steps)

            transformers.append(
                (
                    "skewed",
                    skewed_pipeline,
                    self.skewed_numeric_columns
                )
            )

        # ----------------------------------------------
        # Regular numerical features
        # ----------------------------------------------

        self.regular_numeric_columns = [
            column
            for column in self.continuous_numeric_columns
            if column not in self.skewed_numeric_columns
        ]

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
                    (
                        "scaler",
                        StandardScaler()
                    )
                )

            numeric_pipeline = Pipeline(regular_steps)

            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    self.regular_numeric_columns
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
                    self._create_one_hot_encoder()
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
                "No numerical or categorical features found."
            )

        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        return self

    # --------------------------------------------------
    # 15. FIT PREPROCESSOR
    # --------------------------------------------------

    def fit(self, data):

        data = self._validate_dataframe(data)

        data = self.remove_duplicates(data)

        data = self.feature_engineering(data)

        data = self._clean_non_finite_values(data)

        # Identify numerical and categorical columns.
        self._identify_column_types(data)

        # Normalize categorical values.
        data = self._normalize_categorical_values(data)

        # Fit noise bounds using training data only.
        self.fit_noise_bounds(data)

        # Fit outlier bounds using training data only.
        self.fit_outlier_bounds(data)

        # Handle noise and outliers.
        processed_data = self.handle_noise(data)

        processed_data = self.handle_outliers(
            processed_data
        )

        # Detect skewness.
        self.detect_skewness(processed_data)

        # Build preprocessing pipeline.
        self._build_preprocessing_pipeline()

        # Fit the complete pipeline.
        self.preprocessor.fit(processed_data)

        self.input_columns_ = list(data.columns)

        self.is_fitted = True

        try:
            self.feature_names_out_ = (
                self.preprocessor.get_feature_names_out()
            )

        except Exception:
            self.feature_names_out_ = [
                f"feature_{i}"
                for i in range(
                    self.preprocessor.transform(
                        processed_data.head(1)
                    ).shape[1]
                )
            ]

        return self

    # --------------------------------------------------
    # 16. CONVERT TRANSFORMED DATA TO DATAFRAME
    # --------------------------------------------------

    def _convert_to_dataframe(self, transformed_data, index):

        transformed_data = np.asarray(transformed_data)

        if transformed_data.ndim == 1:
            transformed_data = transformed_data.reshape(-1, 1)

        feature_names = [
            str(name).split("__", 1)[-1]
            for name in self.feature_names_out_
        ]

        if len(feature_names) != transformed_data.shape[1]:

            feature_names = [
                f"feature_{i}"
                for i in range(transformed_data.shape[1])
            ]

        return pd.DataFrame(
            transformed_data,
            columns=feature_names,
            index=index
        )

    # --------------------------------------------------
    # 17. TRANSFORM DATA
    # --------------------------------------------------

    def transform(self, data):

        if not self.is_fitted:
            raise RuntimeError(
                "Preprocessor must be fitted before transformation."
            )

        data = self._validate_dataframe(data)

        # Keep the same columns and order used during fitting.
        data = data.reindex(
            columns=self.input_columns_
        )

        data = self.feature_engineering(data)

        data = self._clean_non_finite_values(data)

        data = self._normalize_categorical_values(data)

        # Apply previously learned noise and outlier bounds.
        data = self.handle_noise(data)

        data = self.handle_outliers(data)

        # Apply fitted preprocessing pipeline.
        transformed_data = self.preprocessor.transform(data)

        return self._convert_to_dataframe(
            transformed_data,
            data.index
        )

    # --------------------------------------------------
    # 18. CHECK WHETHER TARGET CAN BE STRATIFIED
    # --------------------------------------------------

    def _get_stratify_target(self, target):

        if target is None:
            return None

        target = pd.Series(target)

        if target.nunique(dropna=True) < 2:
            return None

        is_classification = (
            not is_numeric_dtype(target)
            or is_bool_dtype(target)
            or (
                pd.api.types.is_integer_dtype(target)
                and target.nunique(dropna=True) <= 20
            )
        )

        if not is_classification:
            return None

        class_counts = target.value_counts()

        if class_counts.min() < 2:
            return None

        number_of_classes = len(class_counts)

        if isinstance(self.test_size, float):
            test_count = int(np.ceil(len(target) * self.test_size))
        else:
            test_count = int(self.test_size)

        train_count = len(target) - test_count

        if (
            test_count < number_of_classes
            or train_count < number_of_classes
        ):
            return None

        return target

    # --------------------------------------------------
    # 19. COMPLETE PREPROCESSING PROCESS
    # --------------------------------------------------

    def preprocess(
        self,
        data,
        target_column=None,
        y=None,
        test_size=None,
        stratify=True
    ):

        data = self._validate_dataframe(data)

        # Separate features and target.
        if target_column is not None:

            if target_column not in data.columns:
                raise ValueError(
                    f"Target column '{target_column}' not found."
                )

            # Remove duplicates before separating target.
            data = self.remove_duplicates(data)

            target = data[target_column]

            features = data.drop(
                columns=[target_column]
            )

        elif y is not None:

            features = data.copy()

            target = pd.Series(y).reset_index(drop=True)

            if len(features) != len(target):
                raise ValueError(
                    "Feature and target lengths do not match."
                )

            # Remove duplicate feature-target rows together.
            combined = features.reset_index(drop=True).copy()

            target_name = "__preprocessing_target__"

            while target_name in combined.columns:
                target_name += "_"

            combined[target_name] = target.values

            combined = combined.drop_duplicates().reset_index(
                drop=True
            )

            target = combined.pop(target_name)

            features = combined

        else:

            raise ValueError(
                "Provide either target_column or y."
            )

        # Remove rows with missing target values.
        valid_target_rows = target.notna()

        features = features.loc[
            valid_target_rows
        ].reset_index(drop=True)

        target = target.loc[
            valid_target_rows
        ].reset_index(drop=True)

        if len(features) < 2:
            raise ValueError(
                "Not enough rows to perform train-test split."
            )

        split_test_size = (
            self.test_size
            if test_size is None
            else test_size
        )

        stratify_target = None

        if stratify:
            stratify_target = self._get_stratify_target(
                target
            )

        # Split the data before fitting preprocessing steps.
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=split_test_size,
            random_state=self.random_state,
            stratify=stratify_target
        )

        # Fit only on training data to prevent data leakage.
        self.fit(X_train)

        # Transform both training and testing data.
        X_train = self.transform(X_train)

        X_test = self.transform(X_test)

        return (
            X_train,
            X_test,
            y_train.reset_index(drop=True),
            y_test.reset_index(drop=True)
        )


# ======================================================
# STANDALONE PREPROCESSING FUNCTION
# ======================================================

def preprocess_data(
    data,
    target_column=None,
    y=None,
    **kwargs
):

    preprocessor = DataPreprocessor(**kwargs)

    return preprocessor.preprocess(
        data=data,
        target_column=target_column,
        y=y
    )