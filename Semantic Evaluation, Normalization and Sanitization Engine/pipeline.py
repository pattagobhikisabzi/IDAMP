"""Orchestrate SENSE: profiling -> consistency -> train-only preprocessing."""
from __future__ import annotations

import time
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .profiling.schema_profiler import SchemaProfiler
    from .profiling.statistical_profiler import StatisticalProfiler
    from .profiling.semantic_profiler import SemanticProfiler
    from .consistency.normalizer import Normalizer
    from .consistency.canonicalizer import Canonicalizer
    from .consistency.consistency_engine import ConsistencyEngine
    from .consistency.utils import parse_formatted_number
    from .numeric.numerical_preprocessor import NumericalPreprocessor
    from .categorical.categorical_preprocessor import CategoricalPreprocessor
    from .profiling.target_selector import TargetSelector
    from .profiling.task_planner import TaskPlanner
except ImportError:
    from profiling.schema_profiler import SchemaProfiler
    from profiling.statistical_profiler import StatisticalProfiler
    from profiling.semantic_profiler import SemanticProfiler
    from consistency.normalizer import Normalizer
    from consistency.canonicalizer import Canonicalizer
    from consistency.consistency_engine import ConsistencyEngine
    from consistency.utils import parse_formatted_number
    from numeric.numerical_preprocessor import NumericalPreprocessor
    from categorical.categorical_preprocessor import CategoricalPreprocessor
    from profiling.target_selector import TargetSelector
    from profiling.task_planner import TaskPlanner


class SENSEPipeline:
    def __init__(
        self,
        schema_profiler=None,
        statistical_profiler=None,
        semantic_profiler=None,
        consistency_engine=None,
        numerical_preprocessor=None,
        categorical_preprocessor=None,
        target_selector=None,
        task_planner=None,
    ):
        self.schema_profiler = schema_profiler or SchemaProfiler()
        self.statistical_profiler = statistical_profiler or StatisticalProfiler()
        self.semantic_profiler = semantic_profiler or SemanticProfiler()
        self.consistency_engine = consistency_engine or ConsistencyEngine(
            normalizer=Normalizer(), canonicalizer=Canonicalizer()
        )
        self.numerical_preprocessor = numerical_preprocessor or NumericalPreprocessor(scaling="standard")
        self.categorical_preprocessor = categorical_preprocessor or CategoricalPreprocessor(
            max_onehot_categories=500
        )
        self.target_selector = target_selector or TargetSelector()
        self.task_planner = task_planner or TaskPlanner()
        self.task_plan_ = None
        self.target_selection_ = None
        self.schema_profile_ = None
        self.statistical_profile_ = None
        self.semantic_profile_ = None
        self.consistent_df_ = None
        self.target_column_ = None
        self.timings_ = {}

    def profile(self, df: pd.DataFrame, user_prompt: str, target_column=None, task_plan=None):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if df.empty:
            raise ValueError("The uploaded dataset has no rows")
        if df.columns.duplicated().any():
            duplicates = df.columns[df.columns.duplicated()].tolist()
            raise ValueError(f"Duplicate column names are not supported: {duplicates}")
        # Model-call budget is per pipeline run; response cache remains available
        # for identical repeated requests on the same pipeline instance.
        if hasattr(self.semantic_profiler, "model_calls_"):
            self.semantic_profiler.model_calls_ = 0
        self.timings_ = {}
        stage_start = time.perf_counter()
        self.schema_profile_ = self.schema_profiler.profile(df)
        self.statistical_profile_ = self.statistical_profiler.profile(df)
        self.timings_["schema_and_statistics_seconds"] = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        # An explicit target is an unambiguous request for supervised learning.
        if target_column is not None:
            if target_column not in df.columns:
                raise ValueError(f"Target column {target_column!r} is not in the DataFrame")
            self.task_plan_ = task_plan or {
                "mode": "supervised", "objective": "unknown", "confidence": 1.0,
                "reasoning": "An explicit target column was supplied.",
            }
        else:
            self.task_plan_ = task_plan or self.task_planner.plan(
                df, user_prompt, self.semantic_profiler
            )

        if self.task_plan_["mode"] == "supervised":
            if target_column is None:
                self.target_selection_ = self.target_selector.select(
                    df, user_prompt, self.semantic_profiler,
                    schema_profile=self.schema_profile_,
                    statistical_profile=self.statistical_profile_,
                    model_response=(self.task_plan_ if self.task_plan_.get("target_column_candidate") is not None else None),
                )
                target_column = self.target_selection_["target_column"]
            else:
                self.target_selection_ = {
                    "target_column": target_column, "confidence": 1.0,
                    "task_type": "user_selected", "reasoning": "Explicit target override supplied.",
                    "resolution": "explicit_override",
                }
        elif self.task_plan_["mode"] in {"unsupervised", "analysis"}:
            self.target_selection_ = None
            target_column = None
        else:
            raise ValueError(f"Unsupported task mode: {self.task_plan_['mode']!r}")

        self.timings_["task_and_target_seconds"] = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        self.semantic_profile_ = self.semantic_profiler.profile(
            df,
            schema_profile=self.schema_profile_,
            statistical_profile=self.statistical_profile_,
            user_prompt=user_prompt,
            target_column=target_column,
        )
        if "target_resolution" in self.semantic_profile_.columns and target_column is not None:
            self.semantic_profile_.loc[
                self.semantic_profile_["column"] == target_column, "target_resolution"
            ] = self.target_selection_["resolution"]
        self.target_column_ = target_column
        self.timings_["semantic_profile_seconds"] = time.perf_counter() - stage_start
        return {
            "schema": self.schema_profile_,
            "statistical": self.statistical_profile_,
            "semantic": self.semantic_profile_,
            "task_plan": self.task_plan_,
            "target_selection": self.target_selection_,
        }

    def transform_consistency(self, df: pd.DataFrame):
        if self.semantic_profile_ is None:
            raise RuntimeError("Run profile() before transform_consistency()")
        stage_start = time.perf_counter()
        self.consistent_df_ = self.consistency_engine.transform(
            df.copy(), self.semantic_profile_,
            schema_profile=self.schema_profile_,
            statistical_profile=self.statistical_profile_,
            semantic_profiler=self.semantic_profiler,
        )
        self.timings_["consistency_seconds"] = time.perf_counter() - stage_start
        return self.consistent_df_

    def _currency_target_warning(self, consistent_df, target_column):
        warnings = []
        meta = self.semantic_profile_
        candidates = []
        for _, row in meta.iterrows():
            col = row["column"]
            concept = str(row.get("semantic_type", "")).lower()
            if "currency" in concept or "currency" in str(col).lower():
                if col != target_column and col in consistent_df.columns:
                    candidates.append(col)
        for col in candidates:
            n = int(consistent_df[col].nunique(dropna=True))
            if n > 1:
                warnings.append(
                    f"The target '{target_column}' appears alongside multiple currency "
                    f"values in '{col}' ({n} distinct values). SENSE does not perform "
                    "foreign-exchange conversion. Convert salaries to one common currency "
                    "or filter to one currency before training if the target must be "
                    "numerically comparable."
                )
                break
        return warnings

    def prepare_training_data(
        self,
        consistent_df: pd.DataFrame | None = None,
        target_column=None,
        test_size: float = 0.20,
        random_state: int = 42,
    ):
        if self.semantic_profile_ is None:
            raise RuntimeError("Run profile() before preparing training data")
        data = consistent_df if consistent_df is not None else self.consistent_df_
        if data is None:
            raise RuntimeError("Run transform_consistency() or supply consistent_df")
        target_column = target_column or self.target_column_
        if target_column not in data.columns:
            raise ValueError(f"Target column {target_column!r} is missing")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be strictly between 0 and 1")

        if pd.api.types.is_numeric_dtype(data[target_column]) and not pd.api.types.is_bool_dtype(data[target_column]):
            target = pd.to_numeric(data[target_column], errors="coerce")
        else:
            target = data[target_column].map(parse_formatted_number)
        valid_target = target.notna()
        dropped_target_rows = int((~valid_target).sum())
        if not valid_target.any():
            raise ValueError(
                "The selected target is not numeric after consistency processing. "
                "Check its semantic representation and Normalizer output."
            )
        working = data.loc[valid_target].copy()
        y = target.loc[valid_target].astype(float)

        profile = self.semantic_profile_.copy()
        target_rows = profile.loc[profile["column"] == target_column]
        if target_rows.empty:
            raise ValueError("Semantic profile does not contain the selected target")
        # Never allow an accidentally target-labelled non-target field to leak
        # into X. Only the caller-selected target is removed from predictors.
        eligible = profile[
            (profile["column"] != target_column)
            & (profile["training_role"] == "feature")
            & (profile["keep_for_training"].astype(bool))
        ]["column"].tolist()
        eligible = [c for c in eligible if c in working.columns]
        if not eligible:
            raise ValueError("No eligible predictor columns remain after semantic profiling")
        X = working[eligible].copy()

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        # Both preprocessors learn all parameters from training rows only.
        self.numerical_preprocessor.fit(X_train_raw, profile)
        self.categorical_preprocessor.fit(X_train_raw, profile)
        numerical_train = self.numerical_preprocessor.transform(X_train_raw)
        numerical_test = self.numerical_preprocessor.transform(X_test_raw)
        categorical_train = self.categorical_preprocessor.transform(X_train_raw)
        categorical_test = self.categorical_preprocessor.transform(X_test_raw)
        features_train = pd.concat([numerical_train, categorical_train], axis=1)
        features_test = pd.concat([numerical_test, categorical_test], axis=1)

        # Deferred raw columns are intentionally not silently discarded: high-
        # cardinality categories/free text can be handled by Learning Module.
        deferred_cat_train = self.categorical_preprocessor.deferred_transform(X_train_raw)
        deferred_cat_test = self.categorical_preprocessor.deferred_transform(X_test_raw)
        deferred_num_train = self.numerical_preprocessor.deferred_transform(X_train_raw)
        deferred_num_test = self.numerical_preprocessor.deferred_transform(X_test_raw)
        deferred_train = pd.concat([deferred_cat_train, deferred_num_train], axis=1)
        deferred_test = pd.concat([deferred_cat_test, deferred_num_test], axis=1)
        warnings = self._currency_target_warning(working, target_column)
        if self.categorical_preprocessor.deferred_reasons_:
            details = "; ".join(
                f"{column}: {reason}"
                for column, reason in self.categorical_preprocessor.deferred_reasons_.items()
            )
            warnings.append("Some categorical/unsupported predictors were preserved outside X_train/X_test: " + details)
        if dropped_target_rows:
            warnings.append(f"Dropped {dropped_target_rows} rows with a missing or unparseable target.")

        return {
            "consistent": data,
            "X_train": features_train,
            "X_test": features_test,
            "y_train": y_train,
            "y_test": y_test,
            "features_train": features_train,
            "features_test": features_test,
            "numerical_train": numerical_train,
            "numerical_test": numerical_test,
            "categorical_train": categorical_train,
            "categorical_test": categorical_test,
            "deferred_train": deferred_train,
            "deferred_test": deferred_test,
            "X_train_raw": X_train_raw,
            "X_test_raw": X_test_raw,
            "target_column": target_column,
            "target_selection": self.target_selection_,
            "warnings": warnings,
            "feature_manifest": {
                "numerical": list(numerical_train.columns),
                "ordinal": list(self.categorical_preprocessor.ordinal_columns_),
                "one_hot": list(categorical_train.columns.difference(self.categorical_preprocessor.ordinal_columns_)),
                "deferred": list(deferred_train.columns),
            },
        }

    def prepare_unsupervised_data(self, consistent_df=None):
        """Prepare all eligible features without selecting a target or creating y."""
        if self.semantic_profile_ is None:
            raise RuntimeError("Run profile() before preparing unsupervised data")
        data = consistent_df if consistent_df is not None else self.consistent_df_
        if data is None:
            raise RuntimeError("Run transform_consistency() or supply consistent_df")
        profile = self.semantic_profile_.copy()
        eligible = profile[
            (profile["training_role"] == "feature")
            & (profile["keep_for_training"].astype(bool))
            & (~profile["is_target"].astype(bool))
        ]["column"].tolist()
        eligible = [c for c in eligible if c in data.columns]
        if not eligible:
            raise ValueError("No eligible feature columns remain for unsupervised analysis")
        X_raw = data[eligible].copy()
        # With no labels there is no y-based split. Fit unsupervised preprocessing
        # on the supplied analysis dataset; evaluation splits belong to the
        # downstream clustering/anomaly/dimensionality-reduction experiment.
        self.numerical_preprocessor.fit(X_raw, profile)
        self.categorical_preprocessor.fit(X_raw, profile)
        numerical = self.numerical_preprocessor.transform(X_raw)
        categorical = self.categorical_preprocessor.transform(X_raw)
        X_processed = pd.concat([numerical, categorical], axis=1)
        deferred = pd.concat([
            self.categorical_preprocessor.deferred_transform(X_raw),
            self.numerical_preprocessor.deferred_transform(X_raw),
        ], axis=1)
        warnings = []
        if self.categorical_preprocessor.deferred_reasons_:
            warnings.append("Some features remain deferred: " + "; ".join(
                f"{c}: {r}" for c, r in self.categorical_preprocessor.deferred_reasons_.items()
            ))
        return {
            "consistent": data, "X_raw": X_raw, "X_processed": X_processed,
            "X_numerical": numerical, "X_categorical": categorical,
            "deferred": deferred, "target_column": None, "y": None,
            "task_plan": self.task_plan_, "target_selection": None,
            "warnings": warnings,
            "feature_manifest": {
                "numerical": list(numerical.columns),
                "ordinal": list(self.categorical_preprocessor.ordinal_columns_),
                "one_hot": list(categorical.columns),
                "deferred": list(deferred.columns),
            },
        }

    def run(
        self,
        df: pd.DataFrame,
        user_prompt: str,
        target_column=None,
        test_size: float = 0.20,
        random_state: int = 42,
    ):
        profiles = self.profile(df, user_prompt, target_column)
        if self.task_plan_.get("mode") == "supervised" and self.task_plan_.get("objective") == "classification":
            raise NotImplementedError(
                "This SENSE preprocessing release currently supports numeric regression targets. "
                "Classification-target encoding and evaluation are planned for the Learning Module."
            )
        consistent = self.transform_consistency(df)
        prepare_start = time.perf_counter()
        if self.task_plan_["mode"] == "unsupervised":
            prepared = self.prepare_unsupervised_data(consistent)
        elif self.task_plan_["mode"] == "analysis":
            prepared = {
                "consistent": consistent, "target_column": None,
                "target_selection": None, "warnings": [],
                "feature_manifest": {"numerical": [], "ordinal": [], "one_hot": [], "deferred": []},
            }
        else:
            prepared = self.prepare_training_data(
                consistent_df=consistent,
                target_column=target_column or self.target_column_,
                test_size=test_size,
                random_state=random_state,
            )
        self.timings_["preprocessing_seconds"] = time.perf_counter() - prepare_start
        prepared["consistency_report"] = self.consistency_engine.last_report_
        loading_warnings = getattr(self.semantic_profiler, "loading_warnings_", [])
        prepared.setdefault("warnings", []).extend(loading_warnings)
        performance = {
            "stage_seconds": dict(self.timings_),
            "total_seconds": float(sum(self.timings_.values())),
            "model_calls": int(getattr(self.semantic_profiler, "model_calls_", 0)),
            "model_call_limit": int(getattr(self.semantic_profiler, "max_model_calls", 0)),
            "quantization": getattr(self.semantic_profiler, "quantization_used_", None),
        }
        return {**profiles, **prepared, "performance": performance}
