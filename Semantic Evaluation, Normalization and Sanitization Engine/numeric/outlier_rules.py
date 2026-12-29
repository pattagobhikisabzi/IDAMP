"""Train-fitted outlier clipping (winsorization) for skewed numeric features."""
from __future__ import annotations

import numpy as np
import pandas as pd


class QuantileClipper:
    """Clip extreme outliers on heavily skewed columns using training quantiles."""

    def __init__(
        self,
        lower_quantile: float = 0.005,
        upper_quantile: float = 0.995,
        skew_threshold: float = 5.0,
    ):
        if not (0.0 <= lower_quantile < upper_quantile <= 1.0):
            raise ValueError("Quantiles must satisfy 0 <= lower_quantile < upper_quantile <= 1")
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)
        self.skew_threshold = float(skew_threshold)
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame) -> "QuantileClipper":
        self.bounds_ = {}
        for col in X.columns:
            s = X[col].dropna()
            if len(s) < 20:
                continue
            skew = float(s.skew())
            if np.isfinite(skew) and abs(skew) > self.skew_threshold:
                lo = float(s.quantile(self.lower_quantile))
                hi = float(s.quantile(self.upper_quantile))
                if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                    self.bounds_[col] = (lo, hi)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.bounds_:
            return X
        out = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            if col in out.columns:
                out[col] = out[col].clip(lower=lo, upper=hi)
        return out

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)
