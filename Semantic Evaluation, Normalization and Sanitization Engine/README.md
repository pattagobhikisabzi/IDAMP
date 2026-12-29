# SENSE — DataPilot ML

SENSE profiles, understands, standardizes, and prepares a dataset before it reaches the Learning Module.

## Pipeline

```text
Original DataFrame
      │
      ├── Schema Profiler ─────────────┐
      ├── Statistical Profiler ────────┤
      └── Semantic Profiler (Qwen) ────┤
                                      ▼
                         Consistency Engine
                    ┌─────────────────────────┐
                    │ Normalizer              │
                    │ Sentence Transformer    │
                    │ Cosine-similarity search│
                    │ Qwen only for uncertain │
                    │ candidate equivalences  │
                    │ Canonicalizer           │
                    └─────────────────────────┘
                                      │
                         Consistent DataFrame
                                      │
                    Numerical + Categorical Prep
                                      │
                               Learning Module
```

## Consistency Engine: how matching works

1. It consumes the Schema, Statistical, and Semantic Profiler DataFrames produced earlier in the same pipeline run. It does not run those profilers again.
2. The Normalizer applies the representation decisions from the Semantic Profiler (for example, numeric-string parsing and datetime parsing).
3. For nominal categorical/boolean columns, the engine embeds each **distinct observed string once** with `sentence-transformers/all-MiniLM-L6-v2`. Embeddings are normalized and nearest-neighbour cosine similarity is used to shortlist candidate pairs. It does not construct a full all-pairs similarity matrix.
4. Very-high-similarity pairs (default cosine >= 0.985) can be accepted automatically. Candidate pairs between the candidate floor (default 0.60) and the automatic threshold are treated as uncertain and sent to the already-configured SemanticProfiler's Qwen resolver in one bounded request (maximum 40 pairs per run). Qwen must confirm exact equivalence; related-but-distinct concepts are not merged.
5. Pairs below the candidate floor are left unchanged. If Qwen is unavailable or its model-call budget is exhausted, uncertain values remain unchanged and the report records that outcome.
6. The Canonicalizer applies only mappings whose source and target are observed values in that same column. Existing validated Semantic Profiler mappings take precedence.

The thresholds and limits are configurable through `ConsistencyEngine(...)`. The default embedding model is lightweight and loaded lazily only when an eligible nominal column has at least two distinct strings. The Qwen model is not loaded a second time: the engine reuses the existing SemanticProfiler instance and its model-call budget.

**Important:** embedding similarity is evidence of similarity, not proof of equivalence. The engine uses a conservative threshold and Qwen confirmation for uncertain pairs. Review `consistency_report["embedding_similarity"]` and `consistency_report["canonicalization"]` before relying on canonicalized values in sensitive analyses.

## Column-preservation guarantee

The consistency stage returns the same original column names, order, and row count. It never drops a source column. Structured values and columns above the configured unique-value limit are skipped by embedding matching and retained unchanged (apart from applicable deterministic text normalization). The preprocessing stage may expand categorical features into multiple encoded columns; unsupported predictors are retained in deferred outputs with reasons.

## Main modules

- `schema_profiler.py` — dtypes, missingness, unique counts.
- `statistical_profiler.py` — numeric/categorical distributions and statistics.
- `semantic_profiler.py` — Qwen-based semantic roles, representations, measurement scales, ordinal mappings, and low-cardinality canonical mappings.
- `normalizer.py` — semantic-role-driven text, numeric, and datetime normalization.
- `consistency_engine.py` — embeddings, cosine candidate search, bounded Qwen resolution, and orchestration.
- `canonicalizer.py` — applies observed and validated canonical mappings.
- `numerical_preprocessor.py`, `categorical_preprocessor.py` — train-fitted numerical processing and ordinal/nominal encoding.
- `task_planner.py`, `target_selector.py` — supervised/unsupervised/analysis mode and exact target resolution.
- `pipeline.py` — end-to-end orchestration.

## Google Colab

1. Select a T4 GPU runtime. Qwen semantic inference requires a supported CUDA GPU and working 4-bit `bitsandbytes`.
2. Run the companion notebook `SENSE_Colab_Run_Final.ipynb`.
3. Upload this package ZIP and your CSV/Excel dataset when prompted.
4. Enter the task prompt. For supervised regression, SENSE resolves the target from the prompt; `target_column=` remains available as an explicit override when using Python directly.
5. Download `SENSE_results.zip` from the notebook's final cell.

Install dependencies with `pip install -r SENSE/requirements.txt`. This includes `sentence-transformers`; its embedding model is downloaded lazily the first time an eligible categorical column is processed. Public model downloads do not require `HF_TOKEN`. Qwen remains lazily loaded by SemanticProfiler and requires the configured 4-bit runtime; SENSE does not silently fall back to a full FP16/FP32 3B model.

## Python usage

```python
from SENSE.pipeline import SENSEPipeline

sense = SENSEPipeline()
result = sense.run(
    df,
    user_prompt="Predict annual salary from the available features.",
)

consistent = result["consistent"]
report = result["consistency_report"]
print(report["embedding_similarity"])
print(report["embedding_summary"])
print(report["canonicalization"])
```

For direct control:

```python
from SENSE.consistency_engine import ConsistencyEngine

engine = ConsistencyEngine(
    candidate_similarity_threshold=0.60,
    auto_accept_threshold=0.985,
    max_qwen_pairs=40,
)
consistent = engine.transform(
    df,
    semantic_profile,
    schema_profile=schema_profile,
    statistical_profile=statistical_profile,
    semantic_profiler=semantic_profiler,
)
```

## Outputs and safeguards

The pipeline returns the original schema/statistical/semantic profiles, `consistent`, preprocessing matrices, deferred columns, warnings, feature manifest, performance metrics, and `consistency_report`. The consistency report contains normalization, canonicalization, per-column embedding summary, and candidate-pair similarity decisions.

- High-cardinality embedding is bounded by `max_unique_values_per_column` (default 2,000 per eligible column). Over-limit and structured columns are reported as skipped, not removed.
- Nearest-neighbour search limits candidate generation to each value's nearest neighbours; Qwen review is globally capped at 40 candidate pairs by default.
- The SemanticProfiler's high-cardinality Qwen mapping pass is disabled by default because that work now belongs to the embedding-assisted Consistency Engine. It can be explicitly re-enabled with `enable_high_cardinality_qwen_mapping=True`, but that is not the recommended default.
- SENSE does not infer currency conversion rates, perform binning, or perform feature selection. Those belong to an explicit downstream policy or the Learning Module.
- Salary values in different currencies are not comparable just because they have been parsed to numbers. SENSE warns when multiple currencies accompany the selected target.
- The current training path supports numeric regression targets. Classification target preparation and actual clustering/anomaly-detection algorithms remain Learning Module work.

## Tests

Run from the extracted package directory:

```bash
python -m pytest -q tests
```

The test suite uses deterministic fake embeddings and scripted Qwen responses, so it does not download either model. The tests verify the pipeline and consistency contracts, Qwen fallback only for uncertain embedding candidates, column preservation, numeric parsing, canonical mappings, unsupervised mode, sparse encoding, and deferred-column behavior. They do not claim to be a live Colab/T4 benchmark; live Qwen and Sentence Transformer downloads should be verified in the user's Colab runtime.
