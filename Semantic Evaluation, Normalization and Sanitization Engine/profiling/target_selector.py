"""Infer the prediction target from the user's natural-language task prompt."""
from __future__ import annotations

import json
import re


class TargetSelector:
    """Resolve one exact DataFrame column as the supervised-learning target.

    The selector reuses the SemanticProfiler's already configured model and
    tokenizer, avoiding a second model allocation on the Colab GPU.
    """

    def __init__(self, confidence_threshold: float = 0.60):
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.confidence_threshold = float(confidence_threshold)
        self.result_ = None

    @staticmethod
    def _normalise_name(value):
        return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()

    @classmethod
    def _resolve_column(cls, proposed, columns):
        """Resolve a model's abbreviated header only when the match is unique.

        Exact matches win. Otherwise accept a unique token-prefix match (the
        common case where an LLM truncates a long survey question), then a
        unique high-overlap normalized match. Always return the original header.
        """
        if proposed is None:
            return None, "null"
        if proposed in columns:
            return proposed, "exact"
        candidate = cls._normalise_name(proposed)
        if not candidate:
            return None, "unresolved"
        candidate_tokens = candidate.split()
        prefix_matches = []
        for col in columns:
            full = cls._normalise_name(col)
            full_tokens = full.split()
            if len(candidate_tokens) >= 2 and full_tokens[:len(candidate_tokens)] == candidate_tokens:
                prefix_matches.append(col)
        if len(prefix_matches) == 1:
            return prefix_matches[0], "unique_header_prefix"
        if len(prefix_matches) > 1:
            return None, "ambiguous_header_prefix"
        # Some models return a meaningful middle phrase (e.g. "annual salary")
        # rather than a literal prefix. Accept it only when all candidate tokens
        # occur in exactly one full header; multiple salary-related columns remain
        # ambiguous and are rejected.
        candidate_set = set(candidate_tokens)
        containment_matches = [
            col for col in columns
            if len(candidate_tokens) >= 2
            and candidate_set.issubset(set(cls._normalise_name(col).split()))
        ]
        if len(containment_matches) == 1:
            return containment_matches[0], "unique_header_token_containment"
        if len(containment_matches) > 1:
            return None, "ambiguous_header_token_containment"
        scored = []
        cset = set(candidate_tokens)
        for col in columns:
            tokens = cls._normalise_name(col).split()
            tset = set(tokens)
            score = len(cset & tset) / max(1, len(cset | tset))
            if candidate in cls._normalise_name(col):
                score = max(score, 0.90)
            scored.append((score, col))
        scored.sort(reverse=True, key=lambda x: x[0])
        if scored and scored[0][0] >= 0.85 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.10):
            return scored[0][1], "unique_normalized_match"
        return None, "unresolved"

    def select(self, df, user_prompt, semantic_profiler, schema_profile=None,
               statistical_profile=None, model_response=None):
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("Provide a natural-language task prompt so SENSE can infer the target.")
        if model_response is not None:
            proposed = model_response.get("target_column_candidate")
            confidence = float(model_response.get("target_confidence", 0.0))
            if proposed is None:
                raise ValueError("The supervised task was identified, but no target column was proposed.")
            target, match_method = self._resolve_column(proposed, list(df.columns))
            if target is None:
                raise ValueError(
                    f"The proposed target {proposed!r} could not be matched uniquely to an actual dataset column."
                )
            if confidence < self.confidence_threshold:
                raise ValueError(f"Target inference confidence ({confidence:.2f}) is below the configured threshold.")
            self.result_ = {
                "target_column": target,
                "model_proposed_column": str(proposed),
                "column_match_method": match_method,
                "confidence": confidence,
                "task_type": str(model_response.get("objective", "unknown")),
                "reasoning": str(model_response.get("reasoning", "")).strip(),
                "resolution": "inferred_from_task_plan",
            }
            return self.result_.copy()

        if not hasattr(semantic_profiler, "_generate_json"):
            raise TypeError("The configured semantic_profiler must expose _generate_json for target inference")

        candidates = []
        for col in df.columns:
            series = df[col]
            try:
                unique_count = int(series.nunique(dropna=True))
            except (TypeError, ValueError):
                unique_count = int(series.dropna().map(repr).nunique())
            samples = []
            seen = set()
            for value in series.dropna().head(8).tolist():
                text = str(value)[:100]
                if text not in seen:
                    seen.add(text)
                    samples.append(text)
            evidence = {"column": str(col), "dtype": str(series.dtype),
                        "non_missing": int(series.notna().sum()),
                        "unique_count": unique_count, "sample_values": samples}
            for frame, label, keys in (
                (schema_profile, "schema", ("missing_percentage", "unique_percentage")),
                (statistical_profile, "statistics", ("data_kind", "mean", "median", "minimum", "maximum")),
            ):
                if frame is not None and "column" in frame.columns:
                    match = frame.loc[frame["column"] == col]
                    if not match.empty:
                        row = match.iloc[0]
                        evidence[label] = {k: row[k] for k in keys if k in frame.columns}
            candidates.append(evidence)

        system = (
            "You are the target-selection component of an automated machine-learning data pipeline. "
            "Infer the single outcome column the user wants to predict from the task prompt and "
            "the supplied exact column names, data types, statistics and examples. Choose ONLY "
            "from the supplied columns. Do not choose an input/predictor, identifier, currency "
            "context, or explanatory field as the target unless the task explicitly asks to predict it. "
            "If the prompt is exploratory, asks only for analysis/cleaning, or does not specify an "
            "outcome that can be identified, return null. Do not infer a target merely because a "
            "column looks numeric. Return JSON only: {\"target_column\": exact_name_or_null, "
            "\"confidence\": number_0_to_1, \"task_type\": \"regression|classification|other|unknown\", "
            "\"reasoning\": short_string}."
        )
        payload = {"task_prompt": user_prompt.strip(), "available_columns": candidates}
        last_error = None
        for attempt in range(2):
            prompt = system if not attempt else system + " Previous output was invalid. Return the exact JSON schema only."
            try:
                response = semantic_profiler._generate_json(prompt, payload)
                proposed = response.get("target_column")
                confidence = float(response.get("confidence", 0.0))
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError(f"Target inference confidence must be between 0 and 1, received {confidence!r}")
                if proposed is None:
                    raise ValueError("The task prompt does not identify a prediction target.")
                target, match_method = self._resolve_column(proposed, list(df.columns))
                if target is None:
                    raise ValueError(
                        f"Model proposed {proposed!r}, but it could not be matched unambiguously "
                        "to an existing DataFrame column."
                    )
                if confidence < self.confidence_threshold:
                    raise ValueError(f"Target inference confidence ({confidence:.2f}) is below the configured threshold.")
                self.result_ = {
                    "target_column": target,
                    "model_proposed_column": str(proposed),
                    "column_match_method": match_method,
                    "confidence": confidence,
                    "task_type": str(response.get("task_type", "unknown")),
                    "reasoning": str(response.get("reasoning", "")).strip(),
                    "resolution": "inferred_from_prompt",
                }
                return self.result_.copy()
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
        raise ValueError(
            "SENSE could not safely resolve the prediction target from the task prompt. "
            "Make the desired outcome explicit (for example, 'Predict annual salary'). "
            "No additional dataset configuration is required. "
            f"Details: {last_error}"
        ) from last_error
