"""Training-only numerical imputation and scaling."""
from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

try:
    from consistency.utils import parse_formatted_number
except ImportError:
    from ..consistency.utils import parse_formatted_number

try:
    from numeric.outlier_rules import QuantileClipper
except ImportError:
    from .outlier_rules import QuantileClipper


class NumericalPreprocessor:
    def __init__(self, scaling: str = "standard", clip_outliers: bool = True):
        scaling = scaling.lower()
        if scaling not in {"standard", "minmax", "robust", "none"}:
            raise ValueError("scaling must be standard, minmax, robust or none")
        self.scaling = scaling
        self.clip_outliers = bool(clip_outliers)
        self.columns_ = []
        self.deferred_columns_ = []
        self.clipper_ = None
        self.imputer_ = None
        self.scaler_ = None
        self.fitted_ = False

    @staticmethod
    def _feature_profile(semantic_profile):
        if not isinstance(semantic_profile, pd.DataFrame) or "column" not in semantic_profile.columns:
            raise TypeError("semantic_profile must contain a 'column' column")
        return semantic_profile.set_index("column", drop=False)

    @staticmethod
    def _contains_complex_values(series: pd.Series) -> bool:
        for value in series.dropna():
            if isinstance(value, (list, tuple, dict, set)) or getattr(value, "ndim", 0) > 0:
                return True
        return False

    @staticmethod
    def _to_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for col in frame.columns:
            s = frame[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                out[col] = pd.to_numeric(s, errors="coerce")
            else:
                out[col] = s.map(parse_formatted_number)
        return out

    def fit(self, X: pd.DataFrame, semantic_profile: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        meta = self._feature_profile(semantic_profile)
        selected = []
        deferred = []
        for col in X.columns:
            if col not in meta.index:
                continue
            row = meta.loc[col]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if bool(row.get("is_target", False)) or str(row.get("training_role", "feature")) != "feature":
                continue
            if not bool(row.get("keep_for_training", True)):
                continue
            rep = str(row.get("representation", "unknown")).lower()
            scale = str(row.get("measurement_scale", "unknown")).lower()
            if rep in {"numeric", "numeric_string", "formatted_numeric_string"} and scale in {"interval", "ratio"}:
                if self._contains_complex_values(X[col]):
                    deferred.append(col)
                else:
                    selected.append(col)
            # Only a declared quantitative column that failed conversion is
            # deferred here. Other unsupported representations are retained
            # by CategoricalPreprocessor, avoiding duplicate deferred columns.
        numeric = self._to_numeric_frame(X[selected]) if selected else pd.DataFrame(index=X.index)
        # An all-missing feature cannot be imputed meaningfully; omit it and
        # record this in columns_ so the transformation never silently fails.
        valid_numeric = [c for c in selected if numeric[c].notna().any()]
        deferred.extend(c for c in selected if c not in valid_numeric)
        self.columns_ = valid_numeric
        self.deferred_columns_ = list(dict.fromkeys(deferred))
        if valid_numeric:
            num_df = numeric[valid_numeric]
            if self.clip_outliers:
                self.clipper_ = QuantileClipper().fit(num_df)
                num_df = self.clipper_.transform(num_df)
            else:
                self.clipper_ = None
            self.imputer_ = SimpleImputer(strategy="median")
            values = self.imputer_.fit_transform(num_df)
            if self.scaling == "standard":
                self.scaler_ = StandardScaler()
            elif self.scaling == "minmax":
                self.scaler_ = MinMaxScaler()
            elif self.scaling == "robust":
                self.scaler_ = RobustScaler()
            else:
                self.scaler_ = None
            if self.scaler_ is not None:
                self.scaler_.fit(values)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Call fit() on the training data before transform()")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if not self.columns_:
            return pd.DataFrame(index=X.index)
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Transform data is missing fitted numeric columns: {missing}")
        num_df = self._to_numeric_frame(X[self.columns_])
        if self.clipper_ is not None:
            num_df = self.clipper_.transform(num_df)
        values = self.imputer_.transform(num_df)
        if self.scaler_ is not None:
            values = self.scaler_.transform(values)
        return pd.DataFrame(values, columns=self.columns_, index=X.index)

    def fit_transform(self, X: pd.DataFrame, semantic_profile: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X, semantic_profile).transform(X)

    def deferred_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        columns = [c for c in self.deferred_columns_ if c in X.columns]
        return X[columns].copy()
