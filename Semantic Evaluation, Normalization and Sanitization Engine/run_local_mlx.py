"""Local Apple Silicon (MLX) runner for the full SENSE pipeline on t.csv.

Runs:
  SchemaProfiler -> StatisticalProfiler -> TaskPlanner -> TargetSelector -> SemanticProfiler (MLX)
  -> ConsistencyEngine (ColumnTriage -> Normalizer -> Canonicalizer -> EntityMatcher + HarrierEmbedder MLX
     -> ReviewQueue + LLMReviewer MLX)
  -> NumericalPreprocessor & CategoricalPreprocessor (train-only fit/transform)

Saves all profiling, consistency, audit, and preprocessed ML outputs to `sense_out/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from pipeline import SENSEPipeline
from profiling.semantic_profiler import SemanticProfiler
from consistency import (
    Canonicalizer,
    ColumnTriage,
    ConsistencyEngine,
    EntityMatcher,
    HarrierEmbedder,
    LLMReviewer,
    Normalizer,
    ReviewQueue,
)

DEFAULT_DATA_PATH = ROOT / "t.csv"
OUT_DIR = ROOT / "sense_out"
CACHE_DIR = ROOT / ".cache"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run SENSE locally with MLX.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV or Excel dataset.")
    ap.add_argument("--prompt", type=str, default=None, help="Natural-language ML task description.")
    ap.add_argument("--target", type=str, default=None, help="Optional explicit target column name.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    user_prompt = args.prompt or input("Describe your ML/analysis task: ").strip()
    if not user_prompt:
        raise ValueError("A task description (--prompt) is required.")
    target_column = args.target

    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(data_path)
    else:
        try:
            df = pd.read_csv(data_path, low_memory=False, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(data_path, low_memory=False, encoding="cp1252")

    print(f"Loaded {data_path.name}: {df.shape[0]} rows x {df.shape[1]} columns")

    # 1. Semantic Profiler (uses MLX Qwen from config.py)
    semantic_profiler = SemanticProfiler(
        backend="mlx",
        model_name=config.SEMANTIC_LLM_MODEL_MLX,
    )

    # 2. Embedding model for EntityMatcher (uses MLX Harrier from config.py)
    embedder = HarrierEmbedder(
        backend="mlx",
        model_name=config.EMBEDDING_MODEL_MLX,
        cache_path=CACHE_DIR / "embeddings.npz",
    )

    # 3. LLM Reviewer for uncertain merges in ReviewQueue (uses MLX from config.py)
    llm_reviewer = LLMReviewer(
        model_name=config.REVIEWER_LLM_MODEL_MLX,
        cache_path=CACHE_DIR / "llm_reviews.json",
    )

    # 4. Consistency Engine
    cons_engine = ConsistencyEngine(
        normalizer=Normalizer(),
        canonicalizer=Canonicalizer(rule_store_path=CACHE_DIR / "canonical_rules.json"),
        entity_matcher=EntityMatcher(mode="safe", use_embeddings=True, embedder=embedder),
        review_queue=ReviewQueue(persistence_path=CACHE_DIR / "review_queue.json"),
        triage=ColumnTriage(),
        auto_profile=False,
        llm_reviewer=llm_reviewer,
    )

    # 5. Run full SENSE pipeline
    sense = SENSEPipeline(
        semantic_profiler=semantic_profiler,
        consistency_engine=cons_engine,
    )
    t0 = time.perf_counter()
    result = sense.run(
        df,
        user_prompt=user_prompt,
        target_column=target_column,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print(f"SENSE completed in {(time.perf_counter() - t0):.1f}s")

    # 6. Save all consistency artefacts:
    #    processed_data.parquet, audit.csv, column_plan.csv, clusters.csv, findings.csv,
    #    column_stats.csv, llm_verdicts.csv (if any), review_sheet.csv (if any), report.md, summary.json
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cons_engine.save_outputs(result["consistency_report"]["run"], OUT_DIR)

    # 7. Save all profiling, consistency-summary, and preprocessed ML outputs
    selected_target = result["target_column"]
    csv_outputs = {
        "schema_profile.csv": result["schema"],
        "statistical_profile.csv": result["statistical"],
        "semantic_profile.csv": result["semantic"],
        "consistent_dataset.csv": result["consistent"],
        "normalization_report.csv": result["consistency_report"]["normalization"],
        "canonicalization_report.csv": result["consistency_report"]["canonicalization"],
        "embedding_similarity_candidates.csv": result["consistency_report"]["embedding_similarity"],
        "embedding_summary.csv": result["consistency_report"]["embedding_summary"],
    }

    if "X_train" in result:
        csv_outputs.update({
            "X_train.csv": result["X_train"],
            "X_test.csv": result["X_test"],
            "y_train.csv": result["y_train"].to_frame(selected_target),
            "y_test.csv": result["y_test"].to_frame(selected_target),
            "deferred_train.csv": result["deferred_train"],
            "deferred_test.csv": result["deferred_test"],
        })
    elif "X_processed" in result:
        csv_outputs.update({
            "X_processed.csv": result["X_processed"],
            "X_raw.csv": result["X_raw"],
            "deferred.csv": result["deferred"],
        })

    for filename, frame in csv_outputs.items():
        if frame is not None:
            frame.to_csv(OUT_DIR / filename, index=False)

    (OUT_DIR / "task_plan.json").write_text(
        json.dumps(result["task_plan"], indent=2, default=str), encoding="utf-8"
    )
    (OUT_DIR / "performance.json").write_text(
        json.dumps(result["performance"], indent=2, default=str), encoding="utf-8"
    )
    (OUT_DIR / "feature_manifest.json").write_text(
        json.dumps(result["feature_manifest"], indent=2, default=str), encoding="utf-8"
    )
    (OUT_DIR / "warnings.txt").write_text(
        "\n".join(result["warnings"]) if result["warnings"] else "No pipeline warnings.",
        encoding="utf-8",
    )

    print(f"All outputs saved to: {OUT_DIR}")
    for p in sorted(OUT_DIR.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    main()
