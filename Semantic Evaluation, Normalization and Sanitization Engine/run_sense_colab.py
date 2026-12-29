# %% [markdown]
# # SENSE — DataPilot ML | Google Colab Runner (Full Pipeline + Consistency + Embedder + LLMReviewer)
#
# Runs the complete SENSE pipeline:
# SchemaProfiler -> StatisticalProfiler -> TaskPlanner -> TargetSelector -> SemanticProfiler (Qwen 4-bit)
# -> ConsistencyEngine (ColumnTriage -> Normalizer -> Canonicalizer -> EntityMatcher + Embedder -> ReviewQueue + LLMReviewer)
# -> NumericalPreprocessor & CategoricalPreprocessor (train-only fit/transform).
#
# **Before running:** choose **Runtime -> Change runtime type -> T4 GPU** (or another CUDA GPU).

# %%
# 1. Upload the SENSE package ZIP and your dataset together.
from google.colab import files
from pathlib import Path
from zipfile import ZipFile
import shutil

uploaded = files.upload()

zip_names = [name for name in uploaded if name.lower().endswith(".zip")]
data_names = [name for name in uploaded if name.lower().endswith((".csv", ".xlsx", ".xls"))]

if len(zip_names) != 1:
    raise ValueError(f"Please upload exactly one SENSE package ZIP. Found: {zip_names}")
if len(data_names) != 1:
    raise ValueError(f"Please upload exactly one CSV or Excel dataset. Found: {data_names}")

package_zip = Path("/content") / zip_names[0]
for name, content in uploaded.items():
    (Path("/content") / name).write_bytes(content)

package_dir = Path("/content/SENSE")
if package_dir.exists():
    shutil.rmtree(package_dir)
with ZipFile(package_zip) as archive:
    archive.extractall("/content")

# Support ZIPs extracted either directly to /content/SENSE or inside a subfolder
if not (package_dir / "pipeline.py").exists():
    candidates = list(Path("/content").glob("**/pipeline.py"))
    if not candidates:
        raise FileNotFoundError("Could not find pipeline.py inside the uploaded ZIP.")
    package_dir = candidates[0].parent

DATA_PATH = Path("/content") / data_names[0]
print("Package:", package_dir)
print("Dataset:", DATA_PATH)

# %% [markdown]
# ## 2. Install dependencies & configure Python path

# %%
import subprocess
import sys

req_file = package_dir / "requirements.txt"
if req_file.exists():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)])

for path in (str(package_dir.parent), str(package_dir)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch

print("Package root:", package_dir)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError(
        "A CUDA GPU is required for the default 4-bit Qwen configuration. "
        "In Colab select Runtime -> Change runtime type -> T4 GPU, then rerun."
    )

# %% [markdown]
# ## 3. Load and inspect your dataset

# %%
import pandas as pd

if DATA_PATH.suffix.lower() == ".csv":
    try:
        df = pd.read_csv(DATA_PATH, low_memory=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_PATH, low_memory=False, encoding="cp1252")
elif DATA_PATH.suffix.lower() in {".xlsx", ".xls"}:
    df = pd.read_excel(DATA_PATH)
else:
    raise ValueError(f"Unsupported dataset format: {DATA_PATH.suffix}")

if df.empty:
    raise ValueError("The uploaded dataset has no rows.")
if df.columns.duplicated().any():
    duplicates = df.columns[df.columns.duplicated()].tolist()
    raise ValueError(f"Duplicate column names found: {duplicates}")

print("Dataset shape:", df.shape)
for i, column in enumerate(df.columns):
    print(f"{i:>2}. {column}")
display(df.head())

# %% [markdown]
# ## 4. Set the prediction task and target

# %%
salary_candidates = [c for c in df.columns if "annual salary" in str(c).lower()]
if len(salary_candidates) == 1:
    TARGET_COLUMN = salary_candidates[0]
    print("Detected target:", TARGET_COLUMN)
else:
    TARGET_COLUMN = input("Enter the exact target column name (or leave blank to auto-detect): ").strip() or None

if TARGET_COLUMN is not None and TARGET_COLUMN not in df.columns:
    raise ValueError(f"Target column {TARGET_COLUMN!r} is not in the dataset.")

USER_PROMPT = input(
    "Describe what you want to predict [default: Predict annual salary using the available features]: "
).strip()
if not USER_PROMPT:
    USER_PROMPT = (
        "Predict annual salary using the available professional, geographical, "
        "educational, and demographic features."
    )

TEST_SIZE = 0.20
RANDOM_STATE = 42

# %% [markdown]
# ## 5. Configure Models (SemanticProfiler + Embedder + LLMReviewer) and Run SENSE

# %%
import time
from IPython.display import display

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

# 1. Semantic Profiler LLM (configured globally in config.py)
semantic_profiler = SemanticProfiler(
    model_name=config.SEMANTIC_LLM_MODEL_CUDA,
    backend="cuda",
    load_in_4bit=config.SEMANTIC_LLM_LOAD_IN_4BIT,
)

# 2. Embedding Model for EntityMatcher (configured globally in config.py)
embedder = HarrierEmbedder(
    backend="sentence_transformers",
    model_name=config.EMBEDDING_MODEL_ST,
    cache_path="/content/.cache/embeddings.npz",
)

# 3. LLMReviewer for uncertain entity merges in ReviewQueue
#    Reuse the already-loaded Qwen model via `generate_fn` so Colab doesn't load a second LLM or require MLX.
def colab_llm_review_fn(prompt: str) -> str:
    semantic_profiler._load_model()
    messages = [{"role": "user", "content": prompt}]
    text = semantic_profiler._tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = semantic_profiler._tokenizer(text, return_tensors="pt").to(semantic_profiler._model.device)
    with semantic_profiler._torch.no_grad():
        out = semantic_profiler._model.generate(**inputs, max_new_tokens=128, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return semantic_profiler._tokenizer.decode(gen, skip_special_tokens=True).strip()

llm_reviewer = LLMReviewer(
    generate_fn=colab_llm_review_fn,
    cache_path="/content/.cache/llm_reviews.json",
    use_logits=False,
)

cons_engine = ConsistencyEngine(
    normalizer=Normalizer(),
    canonicalizer=Canonicalizer(rule_store_path="/content/.cache/canonical_rules.json"),
    entity_matcher=EntityMatcher(mode="safe", use_embeddings=True, embedder=embedder),
    review_queue=ReviewQueue(persistence_path="/content/.cache/review_queue.json"),
    triage=ColumnTriage(),
    auto_profile=False,  # SemanticProfiler already runs in SENSEPipeline
    llm_reviewer=llm_reviewer,
)

sense = SENSEPipeline(
    semantic_profiler=semantic_profiler,
    consistency_engine=cons_engine,
)

start_time = time.time()
result = sense.run(
    df,
    user_prompt=USER_PROMPT,
    target_column=TARGET_COLUMN,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)
elapsed = time.time() - start_time
selected_target = result["target_column"]

print(f"SENSE completed in {elapsed / 60:.1f} minutes")
print("Original dataset:", df.shape)
print("Consistent dataset:", result["consistent"].shape)
print("Encoded X_train:", result["X_train"].shape, "| X_test:", result["X_test"].shape)
print("y_train:", result["y_train"].shape, "| y_test:", result["y_test"].shape)
print("Deferred train:", result["deferred_train"].shape, "| Deferred test:", result["deferred_test"].shape)

display(result["semantic"])
display(result["consistency_report"]["normalization"])
display(result["consistency_report"]["canonicalization"])
display(result["consistency_report"]["findings"])
display(result["consistency_report"]["run"]["llm_verdicts"])

for warning in result["warnings"]:
    print("WARNING:", warning)

# %% [markdown]
# ## 6. Save and download ALL results (profiles, train/test splits, findings, LLM verdicts, review sheet, report)

# %%
import json
from zipfile import ZIP_DEFLATED, ZipFile

OUTPUT_DIR = Path("/content/SENSE_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Save all consistency artefacts (audit.csv, column_plan.csv, clusters.csv, findings.csv,
# column_stats.csv, llm_verdicts.csv, review_sheet.csv, report.md, summary.json, processed_data)
cons_engine.save_outputs(result["consistency_report"]["run"], OUTPUT_DIR)

# Save all profiler and preprocessed ML outputs
frames = {
    "schema_profile.csv": result["schema"],
    "statistical_profile.csv": result["statistical"],
    "semantic_profile.csv": result["semantic"],
    "consistent_dataset.csv": result["consistent"],
    "X_train.csv": result["X_train"],
    "X_test.csv": result["X_test"],
    "y_train.csv": result["y_train"].to_frame(selected_target),
    "y_test.csv": result["y_test"].to_frame(selected_target),
    "numerical_train.csv": result["numerical_train"],
    "numerical_test.csv": result["numerical_test"],
    "categorical_train.csv": result["categorical_train"],
    "categorical_test.csv": result["categorical_test"],
    "deferred_train.csv": result["deferred_train"],
    "deferred_test.csv": result["deferred_test"],
    "normalization_report.csv": result["consistency_report"]["normalization"],
    "canonicalization_report.csv": result["consistency_report"]["canonicalization"],
}
for filename, frame in frames.items():
    frame.to_csv(OUTPUT_DIR / filename, index=False)

(OUTPUT_DIR / "feature_manifest.json").write_text(
    json.dumps(result["feature_manifest"], indent=2, ensure_ascii=False), encoding="utf-8"
)
(OUTPUT_DIR / "warnings.txt").write_text(
    "\n".join(result["warnings"]) if result["warnings"] else "No pipeline warnings.",
    encoding="utf-8",
)

bundle_path = Path("/content/SENSE_results.zip")
with ZipFile(bundle_path, "w", ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_DIR.iterdir()):
        archive.write(path, arcname=path.name)

print("Created:", bundle_path)
files.download(str(bundle_path))
