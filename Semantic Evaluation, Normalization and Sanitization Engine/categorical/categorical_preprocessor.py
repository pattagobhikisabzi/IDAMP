"""Ordinal encoding and train-fitted one-hot encoding for categorical features."""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


_MISSING = "__SENSE_MISSING_VALUE__"


def _is_missing_scalar(value):
    try:
        result = pd.isna(value)
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return False


class CategoricalPreprocessor:
    def __init__(self, max_onehot_categories: int = 500, unknown_ordinal_value: int = -1):
        if max_onehot_categories < 2:
            raise ValueError("max_onehot_categories must be at least 2")
        self.max_onehot_categories = int(max_onehot_categories)
        self.unknown_ordinal_value = int(unknown_ordinal_value)
        self.ordinal_columns_ = []
        self.ordinal_mappings_ = {}
        self.nominal_columns_ = []
        self.deferred_columns_ = []
        self.deferred_reasons_ = {}
        self.encoder_ = None
        self.fitted_ = False

    @staticmethod
    def _profile_index(profile):
        if not isinstance(profile, pd.DataFrame) or "column" not in profile.columns:
            raise TypeError("semantic_profile must contain a 'column' column")
        return profile.set_index("column", drop=False)

    @staticmethod
    def _contains_complex_values(series: pd.Series) -> bool:
        for value in series.dropna():
            if isinstance(value, (list, tuple, dict, set)) or getattr(value, "ndim", 0) > 0:
                return True
        return False

    @staticmethod
    def _as_text_frame(frame):
        out = pd.DataFrame(index=frame.index)
        for col in frame.columns:
            out[col] = frame[col].map(lambda x: _MISSING if _is_missing_scalar(x) else str(x))
        return out

    def fit(self, X: pd.DataFrame, semantic_profile: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        meta = self._profile_index(semantic_profile)
        ordinal, nominal, deferred = [], [], []
        deferred_reasons = {}
        for col in X.columns:
            if col not in meta.index:
                deferred.append(col)
                deferred_reasons[col] = "missing_semantic_profile"
                continue
            row = meta.loc[col]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if bool(row.get("is_target", False)) or str(row.get("training_role", "feature")) != "feature" or not bool(row.get("keep_for_training", True)):
                continue
            scale = str(row.get("measurement_scale", "unknown")).lower()
            rep = str(row.get("representation", "unknown")).lower()
            # Nested arrays/objects are preserved for a downstream structured-
            # data handler; they must not be hashed or flattened into categories.
            if self._contains_complex_values(X[col]):
                deferred.append(col)
                deferred_reasons[col] = "nested_or_structured_values_require_a_structured_data_handler"
                continue
            if scale == "ordinal":
                mapping = row.get("ordinal_mapping", None)
                status = str(row.get("ordinal_mapping_status", "review_required"))
                if isinstance(mapping, dict) and status == "complete" and mapping:
                    ordinal.append(col)
                    self.ordinal_mappings_[col] = {str(k): int(v) for k, v in mapping.items()}
                else:
                    # Fall back to nominal encoding when ordinal order wasn't completed.
                    nominal.append(col)
            elif rep in {"numeric", "numeric_string", "formatted_numeric_string"} and scale in {"interval", "ratio"}:
                # The numerical preprocessor owns this column.
                continue
            elif rep in {"datetime", "datetime_string", "free_text"}:
                # Datetimes and free text are preserved for downstream handlers.
                deferred.append(col)
                deferred_reasons[col] = f"unsupported_representation_or_scale:{rep}/{scale}"
            elif scale == "nominal" or rep in {"categorical_string", "boolean", "mixed", "unknown", "numeric", "numeric_string", "formatted_numeric_string"}:
                # Keep both low- and high-cardinality nominal/fallback columns:
                # OneHotEncoder caps categories at max_onehot_categories.
                nominal.append(col)
            else:
                deferred.append(col)
                deferred_reasons[col] = f"unsupported_representation_or_scale:{rep}/{scale}"
        self.ordinal_columns_ = ordinal
        self.nominal_columns_ = nominal
        self.deferred_columns_ = deferred
        self.deferred_reasons_ = deferred_reasons
        if nominal:
            try:
                self.encoder_ = OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=self.max_onehot_categories,
                    sparse_output=True,
                    dtype=float,
                )
            except TypeError:  # scikit-learn < 1.2
                self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse=True, dtype=float)
            self.encoder_.fit(self._as_text_frame(X[nominal]))
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Call fit() on the training data before transform()")
        pieces = []
        if self.ordinal_columns_:
            ordinal_frame = pd.DataFrame(index=X.index)
            for col in self.ordinal_columns_:
                if col not in X.columns:
                    raise ValueError(f"Transform data is missing fitted ordinal column: {col}")
                mapping = self.ordinal_mappings_[col]
                lookup = {str(k).casefold(): v for k, v in mapping.items()}
                def encode(value):
                    if pd.isna(value):
                        return self.unknown_ordinal_value
                    return mapping.get(str(value), lookup.get(str(value).casefold(), self.unknown_ordinal_value))
                ordinal_frame[col] = X[col].map(encode).astype(float)
            pieces.append(ordinal_frame)
        if self.nominal_columns_:
            missing = [c for c in self.nominal_columns_ if c not in X.columns]
            if missing:
                raise ValueError(f"Transform data is missing fitted categorical columns: {missing}")
            values = self.encoder_.transform(self._as_text_frame(X[self.nominal_columns_]))
            names = self.encoder_.get_feature_names_out(self.nominal_columns_)
            # Keep one-hot features sparse all the way through the returned frame.
            onehot = pd.DataFrame.sparse.from_spmatrix(values, index=X.index, columns=names)
            pieces.append(onehot)
        if not pieces:
            return pd.DataFrame(index=X.index)
        result = pd.concat(pieces, axis=1)
        # Names generated by sklearn can include spaces, punctuation and long
        # survey prompts. Keep them intact for traceability and uniqueness.
        return result

    def fit_transform(self, X: pd.DataFrame, semantic_profile: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X, semantic_profile).transform(X)

    def deferred_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return raw high-cardinality/free-text columns for later learning steps."""
        columns = [c for c in self.deferred_columns_ if c in X.columns]
        return X[columns].copy()
