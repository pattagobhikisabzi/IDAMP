"""Global model and backend configuration for SENSE.

Edit the constants below to switch models or backends across SemanticProfiler,
TaskPlanner, TargetSelector, HarrierEmbedder, LLMReviewer, and runner scripts.
"""
from __future__ import annotations

import platform


def default_device_backend() -> str:
    """Return 'mlx' on Apple Silicon Macs, else 'cuda'."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "cuda"


# ---------------------------------------------------------------------------
# Semantic Profiler / TaskPlanner / TargetSelector LLM
# ---------------------------------------------------------------------------
SEMANTIC_LLM_BACKEND = "auto"  # "auto" | "cuda" | "mlx"
SEMANTIC_LLM_MODEL_CUDA = "Qwen/Qwen2.5-3B-Instruct"
SEMANTIC_LLM_MODEL_MLX = "prism-ml/Ternary-Bonsai-4B-mlx-2bit"
# SEMANTIC_LLM_MODEL_MLX = "prism-ml/Ternary-Bonsai-1.7B-mlx-2bit"
SEMANTIC_LLM_LOAD_IN_4BIT = True
SEMANTIC_LLM_MAX_NEW_TOKENS = 768
SEMANTIC_LLM_MAX_MODEL_CALLS = 64
# ---------------------------------------------------------------------------
# Consistency EntityMatcher Embedding Model
# ---------------------------------------------------------------------------
EMBEDDING_BACKEND = "mlx" if default_device_backend() == "mlx" else "sentence_transformers"
EMBEDDING_MODEL_MLX = "majentik/harrier-oss-v1-0.6b-MLX-4bit"
EMBEDDING_MODEL_ST = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL = EMBEDDING_MODEL_MLX if EMBEDDING_BACKEND == "mlx" else EMBEDDING_MODEL_ST

# ---------------------------------------------------------------------------
# Consistency LLMReviewer Model (for uncertain entity merges)
# ---------------------------------------------------------------------------
REVIEWER_LLM_MODEL_MLX = "prism-ml/Ternary-Bonsai-4B-mlx-2bit"
