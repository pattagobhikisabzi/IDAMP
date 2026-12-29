import re
from collections.abc import Mapping

import pandas as pd


class SemanticProfiler:
    """Infer semantic roles, measurement scales, and preprocessing needs."""

    def __init__(
        self,
        low_cardinality_threshold: float = 0.10,
        max_ordinal_categories: int = 10,
        boolean_match_threshold: float = 0.80,
        column_overrides: dict | None = None,
    ):
        if not 0 <= low_cardinality_threshold <= 1:
            raise ValueError(
                "low_cardinality_threshold must be between 0 and 1."
            )

        if max_ordinal_categories < 2:
            raise ValueError("max_ordinal_categories must be at least 2.")

        if not 0 < boolean_match_threshold <= 1:
            raise ValueError(
                "boolean_match_threshold must be greater than 0 "
                "and at most 1."
            )

        self.low_cardinality_threshold = low_cardinality_threshold
        self.max_ordinal_categories = max_ordinal_categories
        self.boolean_match_threshold = boolean_match_threshold
        self.column_overrides = column_overrides or {}

        self.identifier_keywords = {
            "id", "identifier", "uuid", "guid", "code",
            "customer_id", "product_id", "employee_id",
            "account_id", "record_id", "postal_code",
            "zip_code", "phone_number",
        }

        self.ordinal_keywords = {
            "rating", "rank", "level", "grade",
            "satisfaction", "severity", "priority",
            "education_level", "experience_level",
        }

        self.nominal_keywords = {
            "category", "class", "type", "group",
            "segment", "status", "country", "city",
            "department", "brand", "region", "gender",
        }

        # Patterns are deliberately anchored to the entire value.
        self._positive_boolean_pattern = re.compile(
            r"(?:y(?:e+s*|s+)|yeah+|yep+|"
            r"tru+e*|t|1|on|enabled?)"
        )

        self._negative_boolean_pattern = re.compile(
            r"(?:n(?:o+)?|no+p+e*|nah+|"
            r"fals*e*|f|0|off|disabled?)"
        )

        self.ordinal_vocabularies = [
            ("low", "medium", "high"),
            ("very low", "low", "medium", "high", "very high"),
            ("poor", "fair", "good", "very good", "excellent"),
            ("strongly disagree", "disagree", "neutral",
             "agree", "strongly agree"),
            ("beginner", "intermediate", "advanced", "expert"),
        ]

        self.interval_keywords = {
            "temperature_c", "temperature_f", "celsius",
            "fahrenheit", "calendar_year",
        }

        self.ratio_keywords = {
            "income", "revenue", "salary", "price",
            "amount", "weight", "height", "distance",
            "duration", "age", "count", "quantity",
        }

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize a column name for matching."""
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
        name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
        return name.strip("_").lower()

    @staticmethod
    def _is_complex_value(value) -> bool:
        """Detect cells containing nested or non-scalar values."""
        if isinstance(value, (list, tuple, set, dict, Mapping)):
            return True

        # Arrays, including NumPy arrays, expose a dimensionality.
        if getattr(value, "ndim", 0) > 0:
            return True

        return False

    @staticmethod
    def _unique_ratio(series: pd.Series) -> float:
        """Return distinct non-missing values / non-missing rows."""
        if series.empty:
            return 0.0

        try:
            unique_count = series.nunique(dropna=True)
        except TypeError:
            unique_count = series.dropna().map(repr).nunique()

        return float(unique_count / len(series))

    def _matches_keyword(
        self, column: str, keywords: set[str]
    ) -> bool:
        """Match whole normalized name tokens, including fuzzy typos."""
        normalized = self._normalize_name(column)
        tokens = normalized.split("_")

        # Exact token matching avoids accidental matches such as
        # 'id' inside unrelated words.
        if normalized in keywords or any(
            token in keywords for token in tokens
        ):
            return True

        # Fuzzy matching is limited to sufficiently long tokens.
        # This helps catch 'catgory' without fuzzy-matching 'id'.
        for token in tokens:
            if len(token) < 5:
                continue

            for keyword in keywords:
                if len(keyword) < 5:
                    continue

                similarity = self._similarity(token, keyword)
                if similarity >= 0.88:
                    return True

        return False

    @staticmethod
    def _similarity(left: str, right: str) -> float:
        """Calculate normalized edit similarity."""
        from difflib import SequenceMatcher

        return SequenceMatcher(None, left, right).ratio()

    def _is_identifier_pattern(self, series: pd.Series) -> bool:
        """Detect UUIDs and strings with leading zeros."""
        if series.empty:
            return False

        strings = series.astype(str).str.strip()

        uuid_rate = strings.str.fullmatch(
            r"[0-9a-fA-F]{8}-"
            r"[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{12}"
        ).mean()

        leading_zero_rate = strings.str.fullmatch(
            r"[+-]?0\d+"
        ).mean()

        return bool(uuid_rate >= 0.80 or leading_zero_rate >= 0.50)

    @staticmethod
    def _match_boolean_value(value: str) -> str | None:
        """Return positive, negative, or None for a scalar string."""
        value = str(value).strip().casefold()

        if not value:
            return None

        # Require full-string matches; substrings are not sufficient.
        if SemanticProfiler._positive_boolean_pattern.fullmatch(value):
            return "positive"

        if SemanticProfiler._negative_boolean_pattern.fullmatch(value):
            return "negative"

        return None

    def _detect_boolean_column(
        self, series: pd.Series
    ) -> tuple[bool, float, str]:
        """Estimate boolean evidence using value match rates."""
        values = series.dropna().astype(str).str.strip()
        values = values[values.ne("")]

        if values.empty:
            return False, 0.0, "No usable values"

        matched = values.map(self._match_boolean_value)

        positive_count = int(matched.eq("positive").sum())
        negative_count = int(matched.eq("negative").sum())
        matched_count = positive_count + negative_count

        match_rate = matched_count / len(values)

        # Require evidence for both polarities.
        polarity_coverage = (
            int(positive_count > 0) + int(negative_count > 0)
        ) / 2

        confidence = match_rate * polarity_coverage

        is_boolean = (
            match_rate >= self.boolean_match_threshold
            and positive_count > 0
            and negative_count > 0
        )

        reason = (
            f"{matched_count}/{len(values)} values match boolean "
            f"patterns; positive={positive_count}, "
            f"negative={negative_count}"
        )

        return is_boolean, round(confidence, 3), reason

    def _match_ordinal_vocabulary(
        self, series: pd.Series
    ) -> bool:
        """Check whether observed categories fit a known ordered vocabulary."""
        values = {
            str(value).strip().casefold()
            for value in series.dropna()
        }

        if not values:
            return False

        for vocabulary in self.ordinal_vocabularies:
            known = set(vocabulary)
            if values.issubset(known):
                return True

        return False

    def _classify_categorical(
        self, series: pd.Series, column: str
    ) -> tuple[str, str, float, str]:
        """Return measurement scale, semantic role, confidence, reason."""
        values = series.dropna()

        if values.empty:
            return "unknown", "unknown", 0.0, "No non-missing values"

        # Nested objects are not ordinary scalar categories.
        if any(self._is_complex_value(v) for v in values):
            return (
                "unknown", "complex_data", 0.0,
                "Nested or array-valued cells require separate inspection",
            )

        unique_count = values.nunique()
        normalized_name = self._normalize_name(column)

        if self._matches_keyword(column, self.identifier_keywords):
            return (
                "unknown", "identifier", 0.98,
                "Identifier-like column name",
            )

        if self._is_identifier_pattern(values):
            return (
                "unknown", "identifier", 0.90,
                "UUID or leading-zero identifier pattern",
            )

        is_boolean, boolean_confidence, boolean_reason = (
            self._detect_boolean_column(values)
        )

        if is_boolean:
            return (
                "nominal", "boolean", boolean_confidence, boolean_reason
            )

        if self._match_ordinal_vocabulary(values):
            return (
                "ordinal", "ordered_category", 0.97,
                "Values match a known ordinal vocabulary",
            )

        if self._matches_keyword(column, self.ordinal_keywords):
            if unique_count <= self.max_ordinal_categories:
                return (
                    "ordinal", "ordered_category", 0.80,
                    "Ordinal-like column name and limited categories",
                )

        if self._matches_keyword(column, self.nominal_keywords):
            return (
                "nominal", "category", 0.90,
                "Nominal category-like column name",
            )

        unique_ratio = self._unique_ratio(values)

        if unique_count <= 2:
            return (
                "nominal", "binary_category", 0.85,
                "Two distinct categorical values",
            )

        if unique_ratio <= self.low_cardinality_threshold:
            return (
                "nominal", "category", 0.80,
                "Low-cardinality categorical values",
            )

        return (
            "unknown", "text_or_unclassified", 0.60,
            "Insufficient evidence for a measurement scale",
        )

    def _classify_numeric(
        self, series: pd.Series, column: str
    ) -> tuple[str, str, float, str]:
        """Classify numeric columns using names and observed values."""
        values = series.dropna()

        if values.empty:
            return "unknown", "unknown", 0.0, "No non-missing values"

        if self._matches_keyword(column, self.identifier_keywords):
            return (
                "unknown", "identifier", 0.95,
                "Identifier-like column name",
            )

        if self._is_identifier_pattern(values):
            return (
                "unknown", "identifier", 0.90,
                "Identifier-like value pattern",
            )

        unique_count = values.nunique()
        normalized_name = self._normalize_name(column)

        if unique_count <= 1:
            return (
                "unknown", "constant", 0.99,
                "Constant column has no useful variation",
            )

        # Small integer-coded category columns may be nominal or ordinal.
        if self._matches_keyword(column, self.ordinal_keywords):
            if (
                unique_count <= self.max_ordinal_categories
                and (values % 1 == 0).all()
            ):
                return (
                    "ordinal", "ordered_category", 0.80,
                    "Ordinal-like name and low-cardinality integers",
                )

        if self._matches_keyword(column, self.nominal_keywords):
            if unique_count <= self.max_ordinal_categories:
                return (
                    "nominal", "category", 0.90,
                    "Nominal category-like name and limited values",
                )

        if self._matches_keyword(column, self.interval_keywords):
            return (
                "interval", "measurement", 0.85,
                "Column name suggests an interval-scale measurement",
            )

        if self._matches_keyword(column, self.ratio_keywords):
            return (
                "ratio", "measurement", 0.85,
                "Column name suggests a ratio-scale measurement",
            )

        return (
            "unknown", "numeric_measurement", 0.50,
            "Numeric values detected, but measurement scale is uncertain",
        )

    @staticmethod
    def _recommend_preprocessing(
        scale: str,
        role: str,
        series: pd.Series,
    ) -> dict:
        """Recommend preprocessing without modifying the input."""
        encoding = "none"
        scaling = "none"
        transform = "none"

        if role == "identifier":
            pass

        elif role == "boolean":
            encoding = "binary"

        elif role in {"category", "binary_category"}:
            encoding = "one_hot"

        elif role == "ordered_category":
            encoding = "ordinal"

        elif role == "numeric_measurement" or role == "measurement":
            if scale in {"interval", "ratio"}:
                scaling = "standard_or_robust"
                transform = "consider_log_or_power_transform"

        elif role == "text_or_unclassified":
            encoding = "requires_text_strategy"

        elif role == "complex_data":
            encoding = "requires_structural_handling"

        return {
            "recommended_encoding": encoding,
            "recommended_scaling": scaling,
            "recommended_transform": transform,
        }

    def _inspect_column(
        self, series: pd.Series, column: str
    ) -> dict:
        """Inspect one column and assemble semantic metadata."""
        values = series.dropna()

        if any(self._is_complex_value(v) for v in values):
            scale, role, confidence, reason = (
                "unknown", "complex_data", 0.0,
                "Nested or array-valued cells require separate inspection",
            )

        elif pd.api.types.is_bool_dtype(series):
            scale, role, confidence, reason = (
                "nominal", "boolean", 0.99,
                "Native boolean dtype",
            )

        elif pd.api.types.is_datetime64_any_dtype(series):
            scale, role, confidence, reason = (
                "unknown", "datetime", 0.99,
                "Datetime dtype detected",
            )

        elif pd.api.types.is_numeric_dtype(series):
            scale, role, confidence, reason = self._classify_numeric(
                series, column
            )

        else:
            scale, role, confidence, reason = self._classify_categorical(
                series, column
            )

        recommendations = self._recommend_preprocessing(
            scale, role, series
        )

        return {
            "measurement_scale": scale,
            "semantic_role": role,
            "confidence": round(float(confidence), 3),
            "reason": reason,
            "non_missing_count": int(series.notna().sum()),
            **recommendations,
        }

    def profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """Profile all DataFrame columns and return semantic metadata."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        results = []

        for column in df.columns:
            if column in self.column_overrides:
                override = self.column_overrides[column]
                evidence = self._inspect_column(df[column], column)
                evidence.update(override)
            else:
                evidence = self._inspect_column(df[column], column)

            results.append({
                "column": column,
                **evidence,
            })

        return pd.DataFrame(results)
