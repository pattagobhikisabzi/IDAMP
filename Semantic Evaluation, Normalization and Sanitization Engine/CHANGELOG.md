# SENSE repaired package — changes

## Reliability and correctness fixes

- Added a strict response-contract layer for both Qwen header inference and sample inference.
- Qwen responses are retried once when they are valid JSON but have the wrong top-level structure, omit requested column IDs, or omit required semantic fields.
- Failed multi-column header and sample batches are recursively split down to individual columns. Single-column failures raise a descriptive error; no empty or fabricated semantic profile is substituted.
- Added a JSON syntax-repair fallback. Repaired output still has to pass schema and exact-column-ID validation.
- Reduced default semantic batch size to 2 and sample size to 60; increased output allowance to 640 tokens and limited full-category evidence to 80 unique values per column to reduce oversized requests.
- Fixed numerical preprocessing when a declared numeric feature is entirely missing: the imputer/scaler are now fitted only on non-empty numeric columns.
- Nested lists, tuples, dictionaries, sets, and array-valued feature cells are deferred rather than hashed or expanded into one-hot categories.
- Added empty-data and duplicate-column checks at the pipeline boundary.
- Expanded deterministic tests from 2 to 5, covering Qwen schema retries/splitting, all-missing numeric features, and nested values.

## Validation boundary

The package compiles and all 5 deterministic tests pass in the build environment. These tests use scripted semantic-profiler responses; they do not run the live Qwen model. Live Qwen inference still needs to be exercised in the user's Colab T4 runtime using the included notebook.

## Target inference and high-cardinality canonicalization

- Added `TargetSelector`, which infers the exact outcome column from the natural-language task prompt and dataset evidence, reusing the SemanticProfiler's Qwen model. Explicit target-column override remains supported.
- Updated the Colab workflow so the user provides a task prompt rather than manually selecting a target column.
- Added bounded, batched Qwen canonicalization for high-cardinality nominal categories. Each batch includes frequent observed canonical candidates; only observed-to-observed mappings are accepted.
- Increased the default nominal one-hot category ceiling from 250 to 500 and added explicit deferred-column reasons to pipeline warnings.
- Added a guard against classifying non-unique high-cardinality attributes as record identifiers solely because they contain many distinct labels.

## Task planning and target-header resolution
- Added `TaskPlanner` to distinguish supervised, unsupervised, and exploratory-analysis requests before target selection.
- Added unsupervised preprocessing output without target inference or `y` creation.
- Added safe resolution of uniquely abbreviated target headers to exact original DataFrame column names; ambiguous matches remain errors.
- Updated Colab notebook to support all three task modes and export mode-specific artifacts.


## Resource-bounded execution revision

- Combined task-mode detection and target proposal into one model request; the target selector now deterministically resolves the proposed header to the exact original column instead of making a second inference call.
- Removed the separate header-only semantic inference pass. Full column names, sampled values and local profile evidence are interpreted together in batches of six columns.
- Reduced default generation allowance to 384 tokens and bounded total model calls to 16 per pipeline run. Identical requests are cached within a profiler instance.
- High-cardinality canonicalization is capped to the 120 most frequent distinct labels per column and uses one bounded request per column; incomplete coverage is reported.
- Removed automatic FP16/FP32 fallback. Qwen now requires a CUDA GPU, at least 4 GiB free GPU memory and a working 4-bit bitsandbytes installation; model weights are kept on GPU instead of silently offloading into Colab RAM.
- Changed one-hot encoding to sparse output and verified sparse DataFrame concatenation does not densify the categorical matrix.
- Added per-stage timings, total runtime, model-call count/limit and quantization metadata to `result["performance"]`.
- Updated the Colab notebook and requirements accordingly.
- Deterministic suite: 14 tests passed. Live Qwen/T4 execution is not claimed as tested.

## Embedding-assisted consistency engine
- Reworked `ConsistencyEngine` to consume the existing schema, statistical, and semantic profiles rather than re-running them.
- Added lazy Sentence Transformers embeddings (`all-MiniLM-L6-v2`) over distinct nominal-category values and cosine nearest-neighbour candidate generation.
- Added conservative similarity bands: very-high-similarity pairs can be accepted automatically; uncertain candidates are sent in one bounded request to the existing SemanticProfiler/Qwen instance; low-similarity values remain unchanged.
- Reuses the existing Qwen model and call budget; no second Qwen model is loaded. The semantic profiler's high-cardinality Qwen sweep is disabled by default to avoid redundant, expensive calls.
- Added per-column embedding summaries, candidate-pair decisions, canonicalization reports, and a column/order preservation invariant.
- Added `sentence-transformers` to requirements and a refreshed Colab notebook.
- Deterministic suite: 16 tests passed using fake embeddings and scripted Qwen responses. Live model download/inference on a Colab T4 is not claimed as tested.
