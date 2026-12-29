"""Infer whether a natural-language ML request is supervised or unsupervised."""
from __future__ import annotations

import json


class TaskPlanner:
    MODES = {"supervised", "unsupervised", "analysis"}
    OBJECTIVES = {
        "prediction", "classification", "regression", "clustering",
        "anomaly_detection", "dimensionality_reduction", "association_analysis",
        "exploration", "other", "unknown",
    }

    def __init__(self, confidence_threshold: float = 0.60):
        self.confidence_threshold = float(confidence_threshold)
        self.result_ = None

    def plan(self, df, user_prompt, semantic_profiler):
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("Describe what you want SENSE to do with the dataset.")
        columns = []
        for col in df.columns:
            s = df[col]
            try:
                unique = int(s.nunique(dropna=True))
            except (TypeError, ValueError):
                unique = int(s.dropna().map(repr).nunique())
            samples = list(dict.fromkeys(str(v)[:80] for v in s.dropna().head(4)))
            columns.append({"column": str(col), "dtype": str(s.dtype),
                            "unique_count": unique, "samples": samples})
        system = (
            "Classify the user's data-analysis/ML request. A supervised task predicts a known outcome "
            "from labelled examples and requires one target column. An unsupervised task finds structure "
            "without a target: clustering/segmentation, anomaly or outlier detection, dimensionality "
            "reduction, association/pattern discovery, or representation learning. Dataset exploration, "
            "profiling, cleaning, and visualization alone are analysis, not supervised prediction. "
            "Do not infer supervised merely because a numeric column exists. Do not invent a target. "
            "For supervised tasks, also identify the single intended target from the supplied exact "
            "column names; a shortened but recognizable header is acceptable and will be resolved "
            "against the actual names by a separate deterministic matcher. For unsupervised and "
            "analysis tasks, target_column must be null. Return JSON only: "
            "{\"mode\":\"supervised|unsupervised|analysis\", "
            "\"objective\":\"prediction|classification|regression|clustering|anomaly_detection|"
            "dimensionality_reduction|association_analysis|exploration|other|unknown\", "
            "\"target_column\":\"candidate column name or null\", "
            "\"target_confidence\":<float 0.0-1.0>, \"confidence\":<float 0.0-1.0>, "
            "\"reasoning\":\"short explanation\"}."
        )
        response = semantic_profiler._generate_json(system, {
            "task_prompt": user_prompt.strip(), "dataset_shape": list(df.shape),
            "columns": columns,
        })
        mode = str(response.get("mode", "")).lower().strip()
        objective = str(response.get("objective", "unknown")).lower().strip()
        confidence = float(response.get("confidence", 0.0))
        if mode not in self.MODES:
            raise ValueError(f"Task planner returned unsupported mode: {mode!r}")
        if objective not in self.OBJECTIVES:
            objective = "unknown"
        if not 0 <= confidence <= 1:
            raise ValueError("Task planner confidence must be between 0 and 1")
        if confidence < self.confidence_threshold:
            raise ValueError(
                "SENSE could not confidently determine whether the request is supervised, "
                "unsupervised, or exploratory. Please make the objective clearer."
            )
        target_candidate = response.get("target_column") if mode == "supervised" else None
        if mode == "supervised" and (not isinstance(target_candidate, str) or not target_candidate.strip()):
            raise ValueError(
                "SENSE identified a supervised task but could not identify its target column. "
                "Make the outcome explicit in the task description."
            )
        target_confidence = response.get("target_confidence", confidence if target_candidate else 0.0)
        try:
            target_confidence = float(target_confidence)
        except (TypeError, ValueError):
            target_confidence = 0.0
        if not 0.0 <= target_confidence <= 1.0:
            target_confidence = 0.0
        self.result_ = {"mode": mode, "objective": objective,
                        "confidence": confidence,
                        "target_column_candidate": target_candidate,
                        "target_confidence": target_confidence,
                        "reasoning": str(response.get("reasoning", "")).strip()}
        return self.result_.copy()
