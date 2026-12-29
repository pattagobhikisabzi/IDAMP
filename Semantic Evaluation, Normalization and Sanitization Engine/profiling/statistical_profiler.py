import numpy as np
import pandas as pd

from scipy import stats


class StatisticalProfiler:
    """
    Generate descriptive statistics and pairwise statistical tests.

    profile():
        One row per column, including numeric or categorical statistics.

    analyze_relationships():
        Pairwise numeric correlations, categorical chi-square tests,
        and numeric-versus-categorical ANOVA tests.
    """

    def __init__(self, quantiles=(0.25, 0.50, 0.75)):
        quantiles = tuple(quantiles)

        if any(not isinstance(q, (int, float)) for q in quantiles):
            raise TypeError("Quantiles must be numeric.")

        if any(not 0 <= q <= 1 for q in quantiles):
            raise ValueError("Quantiles must be between 0 and 1.")

        if len(set(quantiles)) != len(quantiles):
            raise ValueError("Quantiles must not contain duplicates.")

        self.quantiles = tuple(sorted(quantiles))

    @staticmethod
    def _is_complex_value(value):
        """Identify nested values that need separate processing."""
        if isinstance(value, (list, tuple, dict, set)):
            return True

        return getattr(value, "ndim", 0) > 0

    @classmethod
    def _is_complex_series(cls, series):
        """Check whether a column contains nested values."""
        return any(
            cls._is_complex_value(value)
            for value in series.dropna()
        )

    @staticmethod
    def _safe_mode(series):
        """Return the first mode, or None if it cannot be calculated."""
        try:
            modes = series.mode(dropna=True)
            return modes.iloc[0] if not modes.empty else None
        except (TypeError, ValueError):
            return None

    def _profile_numeric(self, series):
        """Calculate descriptive statistics for a numeric column."""
        values = series.dropna().astype(float)

        result = {
            "data_kind": "numeric",
            "mean": None,
            "median": None,
            "mode": self._safe_mode(values),
            "variance": None,
            "std_dev": None,
            "minimum": None,
            "maximum": None,
            "range": None,
            "skewness": None,
            "kurtosis": None,
            "iqr": None,
            "outlier_count": None,
            "outlier_percentage": None,
            "category_count": None,
            "top_category": None,
            "top_category_frequency": None,
            "top_category_percentage": None,
            "category_entropy": None,
        }

        # Empty and all-NaN numeric columns have no distribution.
        if values.empty:
            return result

        # Avoid misleading calculations on infinities.
        finite = values[np.isfinite(values)]

        if finite.empty:
            result["data_kind"] = "numeric_non_finite"
            return result

        result.update({
            "mean": float(finite.mean()),
            "median": float(finite.median()),
            "minimum": float(finite.min()),
            "maximum": float(finite.max()),
            "range": float(finite.max() - finite.min()),
        })

        if len(finite) >= 2:
            result["variance"] = float(finite.var(ddof=1))
            result["std_dev"] = float(finite.std(ddof=1))

        if len(finite) >= 3 and finite.nunique() > 1:
            result["skewness"] = float(finite.skew())
            result["kurtosis"] = float(finite.kurt())

        # Configurable quantiles.
        for q, value in finite.quantile(self.quantiles).items():
            result[f"quantile_{q:g}"] = float(value)

        # IQR-based outlier detection.
        q1 = float(finite.quantile(0.25))
        q3 = float(finite.quantile(0.75))
        iqr = q3 - q1

        result["iqr"] = float(iqr)

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (finite < lower_bound) | (finite > upper_bound)
        outlier_count = int(outlier_mask.sum())

        result["outlier_count"] = outlier_count
        result["outlier_percentage"] = float(
            100 * outlier_count / len(finite)
        )

        # Keep the bounds available for downstream validation.
        result["outlier_lower_bound"] = float(lower_bound)
        result["outlier_upper_bound"] = float(upper_bound)

        return result

    def _profile_categorical(self, series):
        """Calculate descriptive statistics for categorical columns."""
        result = {
            "data_kind": "categorical",
            "mean": None,
            "median": None,
            "mode": None,
            "variance": None,
            "std_dev": None,
            "minimum": None,
            "maximum": None,
            "range": None,
            "skewness": None,
            "kurtosis": None,
            "iqr": None,
            "outlier_count": None,
            "outlier_percentage": None,
            "category_count": None,
            "top_category": None,
            "top_category_frequency": None,
            "top_category_percentage": None,
            "category_entropy": None,
        }

        values = series.dropna()

        if values.empty:
            result["data_kind"] = "empty"
            return result

        # Nested objects are not treated as ordinary categories.
        if self._is_complex_series(values):
            result["data_kind"] = "complex"
            return result

        try:
            counts = values.value_counts(dropna=True)
        except (TypeError, ValueError):
            result["data_kind"] = "unclassified"
            return result

        if counts.empty:
            return result

        total = int(counts.sum())
        top_category = counts.index[0]
        top_frequency = int(counts.iloc[0])

        proportions = counts / total
        entropy = float(
            -(proportions * np.log2(proportions)).sum()
        )

        result.update({
            "mode": top_category,
            "category_count": int(len(counts)),
            "top_category": top_category,
            "top_category_frequency": top_frequency,
            "top_category_percentage": (
                100 * top_frequency / total
            ),
            "category_entropy": entropy,
        })

        return result

    def profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return descriptive statistics, one row per DataFrame column.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        results = []

        for column in df.columns:
            series = df[column]

            row = {
                "column": column,
                "dtype": str(series.dtype),
                "row_count": len(series),
                "missing_count": int(series.isna().sum()),
                "missing_percentage": (
                    float(series.isna().mean() * 100)
                    if len(series) else 0.0
                ),
                "non_missing_count": int(series.notna().sum()),
            }

            # Booleans are categorical, not numeric measurements.
            if pd.api.types.is_bool_dtype(series):
                evidence = self._profile_categorical(series)

            elif pd.api.types.is_numeric_dtype(series):
                evidence = self._profile_numeric(series)

            elif pd.api.types.is_datetime64_any_dtype(series):
                evidence = {
                    "data_kind": "datetime",
                    "minimum": series.min(),
                    "maximum": series.max(),
                    "category_count": None,
                    "mode": self._safe_mode(series),
                }

            else:
                evidence = self._profile_categorical(series)

            row.update(evidence)
            results.append(row)

        return pd.DataFrame(results)

    def analyze_relationships(
        self,
        df: pd.DataFrame,
        min_category_size: int = 2,
    ) -> pd.DataFrame:
        """
        Run appropriate pairwise statistical tests.

        Numeric/numeric:
            Pearson, Spearman, Kendall.

        Categorical/categorical:
            Chi-square independence test.

        Numeric/categorical:
            One-way ANOVA, where group sizes permit.

        These tests identify associations, not causation.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if min_category_size < 1:
            raise ValueError("min_category_size must be positive.")

        numeric_columns = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and not self._is_complex_series(df[col])
        ]

        categorical_columns = [
            col for col in df.columns
            if not pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and not pd.api.types.is_datetime64_any_dtype(df[col])
            and not self._is_complex_series(df[col])
        ]

        results = []

        def add_result(
            col1, col2, test_name, statistic, p_value,
            sample_size, details=None
        ):
            results.append({
                "column_1": col1,
                "column_2": col2,
                "test": test_name,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "sample_size": int(sample_size),
                "details": details,
            })

        # 1. Numeric versus numeric: correlations.
        for i, col1 in enumerate(numeric_columns):
            for col2 in numeric_columns[i + 1:]:
                pair = df[[col1, col2]].dropna()

                pair = pair[
                    np.isfinite(pair[col1])
                    & np.isfinite(pair[col2])
                ]

                if len(pair) < 3:
                    continue

                if (
                    pair[col1].nunique() < 2
                    or pair[col2].nunique() < 2
                ):
                    continue

                for test_name, test_func in (
                    ("pearson", stats.pearsonr),
                    ("spearman", stats.spearmanr),
                    ("kendall", stats.kendalltau),
                ):
                    test_result = test_func(pair[col1], pair[col2])

                    add_result(
                        col1,
                        col2,
                        test_name,
                        test_result.statistic,
                        test_result.pvalue,
                        len(pair),
                    )

        # 2. Categorical versus categorical: chi-square.
        for i, col1 in enumerate(categorical_columns):
            for col2 in categorical_columns[i + 1:]:
                pair = df[[col1, col2]].dropna()

                if pair.empty:
                    continue

                try:
                    table = pd.crosstab(pair[col1], pair[col2])
                except (TypeError, ValueError):
                    continue

                if table.shape[0] < 2 or table.shape[1] < 2:
                    continue

                chi2, p_value, dof, expected = (
                    stats.chi2_contingency(table)
                )

                add_result(
                    col1,
                    col2,
                    "chi_square",
                    chi2,
                    p_value,
                    len(pair),
                    details={
                        "degrees_of_freedom": int(dof),
                        "minimum_expected_frequency": float(
                            expected.min()
                        ),
                    },
                )

        # 3. Numeric versus categorical: one-way ANOVA.
        for numeric_col in numeric_columns:
            for category_col in categorical_columns:
                pair = df[[numeric_col, category_col]].dropna()

                pair = pair[np.isfinite(pair[numeric_col])]

                if pair.empty:
                    continue

                try:
                    groups = [
                        group[numeric_col].to_numpy()
                        for _, group in pair.groupby(
                            category_col, observed=True
                        )
                        if len(group) >= min_category_size
                    ]
                except (TypeError, ValueError):
                    continue

                if len(groups) < 2:
                    continue

                # ANOVA needs at least some variation within groups.
                if all(np.var(group) == 0 for group in groups):
                    if len({group[0] for group in groups}) == 1:
                        continue

                try:
                    test_result = stats.f_oneway(*groups)
                except (ValueError, FloatingPointError):
                    continue

                if not (
                    np.isfinite(test_result.statistic)
                    and np.isfinite(test_result.pvalue)
                ):
                    continue

                sample_size = sum(len(group) for group in groups)

                add_result(
                    numeric_col,
                    category_col,
                    "one_way_anova",
                    test_result.statistic,
                    test_result.pvalue,
                    sample_size,
                    details={"groups_tested": len(groups)},
                )

        return pd.DataFrame(
            results,
            columns=[
                "column_1",
                "column_2",
                "test",
                "statistic",
                "p_value",
                "sample_size",
                "details",
            ],
        )