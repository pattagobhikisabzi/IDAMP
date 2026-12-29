from __future__ import annotations

import sys
import time
from pathlib import Path
import pandas as pd

from consistency import (
    ConsistencyEngine,
    Normalizer,
    Canonicalizer,
    EntityMatcher,
    ReviewQueue,
    HarrierEmbedder,
)
from profiling.semantic_profiler import SemanticProfiler


DATASET_PATH = Path("/Users/priyanshuchouhan/projects/major/hari/t.csv")

TARGET_COLUMN = (
    "What is your annual salary? (You'll indicate the currency in a later question. "
    "If you are part-time or hourly, please enter an annualized equivalent -- what you "
    "would earn if you worked the job 40 hours a week, 52 weeks a year.)"
)


def run_evaluation(sample_rows: int | None = 2000):
    print("=" * 80)
    print("SENSE Consistency Module: End-to-End Evaluation on t.csv")
    print("=" * 80)

    if not DATASET_PATH.exists():
        print(f"Dataset not found at {DATASET_PATH}")
        return

    # Load dataset
    print(f"Loading dataset from: {DATASET_PATH}")
    if sample_rows:
        print(f"Evaluating on sample of {sample_rows} rows for rapid verification...")
        df = pd.read_csv(DATASET_PATH, nrows=sample_rows)
    else:
        print("Evaluating on full dataset (27,940 rows)...")
        df = pd.read_csv(DATASET_PATH)

    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    # Step 1: Semantic Profiling
    print("Step 1: Running Semantic Profiler to extract column roles & directives...")
    t0 = time.time()
    profiler = SemanticProfiler()
    profile_df = profiler.profile(df)
    t_prof = time.time() - t0
    print(f"Profiling completed in {t_prof:.2f}s")
    print(
        profile_df[
            ["column", "semantic_role", "semantic_concept", "needs_consistency_check"]
        ].head(10).to_string(index=False)
    )
    print("\n" + "-" * 80)

    # Step 2: Initialize Consistency Components with Harrier-OSS Embeddings
    print("Step 2: Initializing Consistency Engine with MLX Harrier-OSS Embedder...")
    embedder = HarrierEmbedder(
        model_name="majentik/harrier-oss-v1-0.6b-MLX-4bit",
        cache_path="country_embeddings.csv",
        lazy_load=True,
    )

    normalizer = Normalizer(
        casing="title",
        strip_whitespace=True,
        collapse_whitespace=True,
        normalize_unicode=True,
    )

    canonicalizer = Canonicalizer(
        include_domain_taxonomies=True,
    )

    entity_matcher = EntityMatcher(
        match_threshold=0.88,
        review_threshold=0.75,
        use_embeddings=True,
        embedder=embedder,
    )

    review_queue = ReviewQueue(persistence_path="review_queue.json")

    engine = ConsistencyEngine(
        normalizer=normalizer,
        canonicalizer=canonicalizer,
        entity_matcher=entity_matcher,
        review_queue=review_queue,
    )

    # Step 3: Run Consistency with Strict Target Column Protection
    print(f"\nStep 3: Executing Consistency Pipeline...")
    print(f"Strict Target Variable Protection enabled for:\n  -> '{TARGET_COLUMN}'\n")

    # Known reference list for standard country names
    country_references = [
        "United States",
        "United Kingdom",
        "Canada",
        "Australia",
        "Germany",
        "Netherlands",
        "France",
        "Spain",
        "Ireland",
        "New Zealand",
        "Belgium",
        "Switzerland",
        "Sweden",
        "Japan",
        "India",
        "Italy",
        "Denmark",
        "Norway",
        "Austria",
        "Poland",
        "Portugal",
        "Mexico",
        "Brazil",
        "Singapore",
        "South Africa",
    ]

    references = {
        "What country do you work in?": country_references,
    }

    t0 = time.time()
    results = engine.run(
        df=df,
        target_column=TARGET_COLUMN,
        reference_values=references,
        profiler_metadata=profile_df,
        auto_resolve_policy="threshold",
    )
    t_run = time.time() - t0
    print(f"Consistency pipeline executed in {t_run:.2f}s\n")

    orig_df = results["original_data"]
    proc_df = results["processed_data"]

    # Step 4: Verification of Target Column Integrity
    print("=" * 80)
    print("TARGET VARIABLE INTEGRITY CHECK")
    print("=" * 80)
    target_identical = proc_df[TARGET_COLUMN].equals(orig_df[TARGET_COLUMN])
    print(f"Target column bit-for-bit identical before and after: {target_identical}")
    if not target_identical:
        print("ERROR: Target column was mutated!")
        sys.exit(1)
    else:
        print("SUCCESS: Target column perfectly preserved with zero modifications.\n")

    # Step 5: Before and After Consistency Metrics
    print("=" * 80)
    print("BEFORE vs AFTER CONSISTENCY METRICS")
    print("=" * 80)

    key_columns = [
        "What country do you work in?",
        "Please indicate the currency",
        "What industry do you work in?",
        "What is your gender?",
    ]

    for col in key_columns:
        if col in df.columns:
            u_before = orig_df[col].nunique()
            u_after = proc_df[col].nunique()
            reduction = ((u_before - u_after) / u_before * 100) if u_before > 0 else 0
            print(f"Column: '{col}'")
            print(f"  Unique count Before : {u_before}")
            print(f"  Unique count After  : {u_after}")
            print(f"  Cardinality Reduction: {reduction:.1f}%\n")

    # Step 6: Detailed Inspection of Country Sanitization
    c_col = "What country do you work in?"
    if c_col in df.columns:
        print("Top 15 Countries Before Sanitization:")
        print(orig_df[c_col].value_counts().head(15).to_string())
        print("\nTop 15 Countries After Sanitization:")
        print(proc_df[c_col].value_counts().head(15).to_string())

    # Step 7: Inspect Transformation Audit
    print("\n" + "=" * 80)
    print("TRANSFORMATION AUDIT SUMMARY")
    print("=" * 80)
    audit_df = results["audit"]
    if not audit_df.empty:
        print(f"Total audit transformations recorded: {len(audit_df)}")
        print(audit_df[["column", "operation", "occurrences"]].drop_duplicates().head(15).to_string(index=False))

    # Step 8: Pending Review Queue
    pending_df = results["review_queue"]
    print(f"\nItems in Review Queue: {len(pending_df)}")
    if not pending_df.empty:
        print(pending_df[["column", "original_value", "candidate_value", "confidence", "reason"]].head(10).to_string(index=False))

    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)


if __name__ == "__main__":
    run_evaluation(sample_rows=3000)
