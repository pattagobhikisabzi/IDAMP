from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

log = logging.getLogger("consistency.embedder")

try:
    from config import EMBEDDING_BACKEND, EMBEDDING_MODEL_MLX, EMBEDDING_MODEL_ST
except ImportError:
    EMBEDDING_BACKEND = "mlx"
    EMBEDDING_MODEL_MLX = "majentik/harrier-oss-v1-0.6b-MLX-4bit"
    EMBEDDING_MODEL_ST = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_MODEL = EMBEDDING_MODEL_MLX


def free_mlx_memory() -> None:
    """Drop MLX's cached (freed) GPU buffers; safe no-op when MLX is not installed."""
    gc.collect()
    try:
        import mlx.core as mx

        fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if fn:
            fn()
    except Exception:
        pass


def mlx_memory_gb() -> dict | None:
    """Active / peak MLX memory in GB (None if MLX is unavailable)."""
    try:
        import mlx.core as mx

        act = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
        peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return {"active_gb": round(act() / 1e9, 2), "peak_gb": round(peak() / 1e9, 2)}
    except Exception:
        return None


class EmbeddingUnavailable(RuntimeError):
    """Raised when no embedding backend can be loaded (pipeline falls back to lexical-only)."""


def knn_cosine(emb: np.ndarray, k: int, causal_limit: int | None = None, chunk: int = 1024, causal: bool = True):
    """
    Chunked exact cosine kNN over L2-normalised rows.
    Row i may only see rows j < min(i, causal_limit) ("higher-ranked" values).  That is what a
    frequency-ordered leader clustering needs and it also halves the work.
    Returns (idx[n,k], sim[n,k]); missing slots are idx=-1, sim=-inf.
    """
    n = emb.shape[0]
    lim = n if causal_limit is None else min(causal_limit, n)
    idx_out = np.full((n, max(k, 1)), -1, dtype=np.int64)
    sim_out = np.full((n, max(k, 1)), -np.inf, dtype=np.float32)
    if not causal:
        lim = n
    kk = min(k, lim - (0 if causal else 1))
    if kk <= 0:
        return idx_out, sim_out
    cols = np.arange(lim)[None, :]
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        S = emb[a:b] @ emb[:lim].T
        rows = np.arange(a, b)[:, None]
        S[(cols >= rows) if causal else (cols == rows)] = -np.inf
        part = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        ps = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-ps, axis=1)
        idx_out[a:b, :kk] = np.take_along_axis(part, order, axis=1)
        sim_out[a:b, :kk] = np.take_along_axis(ps, order, axis=1)
    idx_out[~np.isfinite(sim_out)] = -1
    return idx_out, sim_out


class HarrierEmbedder:
    """
    Embedding service (default: MLX Harrier-OSS 0.6B 4-bit on Apple Silicon).

    * Only texts you pass are embedded, each distinct text once, ever (persistent .npz cache).
    * Cache is a single compressed float16 file keyed by backend+model, written atomically.
    * Texts are length-sorted before batching so padding waste is minimal.
    * `embed_fn` lets you plug any callable (tests, other models) without touching the pipeline.
    * backend="sentence_transformers" works on non-Apple machines.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_path: str | Path | None = None,
        batch_size: int = 64,
        max_length: int = 64,
        lazy_load: bool = True,
        backend: str = EMBEDDING_BACKEND,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        persist_cache: bool = True,
    ):
        self.backend = "custom" if embed_fn is not None else backend
        self.model_name = model_name or (
            EMBEDDING_MODEL_MLX if self.backend == "mlx" else EMBEDDING_MODEL_ST
        )
        self.embed_fn = embed_fn
        self.batch_size = batch_size
        self.max_length = max_length
        self.persist_cache = persist_cache
        self.cache_path = Path(cache_path or ".cache_harrier_embeddings.npz").with_suffix(".npz")
        self._model = None
        self._tokenizer = None
        self._mx = None
        self._cache: dict[str, np.ndarray] = {}
        self.dim: int | None = None
        self.stats = {"requested": 0, "cache_hits": 0, "computed": 0, "batches": 0, "seconds": 0.0}
        self._load_cache()
        if not lazy_load:
            self.ensure_ready()

    # ------------------------------------------------------------------ cache
    def _tag(self) -> str:
        return f"{self.backend}|{self.model_name}|{self.max_length}"

    def _load_cache(self) -> None:
        if not self.persist_cache or not self.cache_path.exists():
            return
        try:
            with np.load(self.cache_path, allow_pickle=False) as z:
                if str(z["tag"]) != self._tag():
                    return
                keys, vecs = z["keys"].tolist(), z["vecs"]
            self._cache = {k: vecs[i] for i, k in enumerate(keys)}
            if len(vecs):
                self.dim = int(vecs.shape[1])
        except Exception as exc:  # corrupt cache is not fatal
            log.warning("Ignoring unreadable embedding cache %s: %s", self.cache_path, exc)

    def _save_cache(self) -> None:
        if not self.persist_cache or not self._cache:
            return
        try:
            keys = np.array(list(self._cache.keys()))
            vecs = np.vstack(list(self._cache.values())).astype(np.float16)
            tmp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npz")
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tmp, keys=keys, vecs=vecs, tag=np.array(self._tag()))
            os.replace(tmp, self.cache_path)
        except Exception as exc:
            log.warning("Could not persist embedding cache: %s", exc)

    # ------------------------------------------------------------------ loading
    def ensure_ready(self) -> None:
        if self.embed_fn is not None or self._model is not None:
            return
        try:
            if self.backend == "mlx":
                import mlx.core as mx
                from mlx_embeddings import load

                self._model, self._tokenizer = load(self.model_name)
                self._tokenizer.padding_side = "left"
                self._mx = mx
            elif self.backend == "sentence_transformers":
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            else:
                raise ValueError(f"Unknown embedding backend {self.backend!r}")
        except Exception as exc:
            raise EmbeddingUnavailable(
                f"Could not load embedding backend '{self.backend}' model '{self.model_name}': {exc}"
            ) from exc

    def unload(self) -> None:
        """Release the model/tokenizer (the text->vector cache stays). It reloads lazily on next use."""
        if self.embed_fn is not None or self._model is None:
            return
        self._model = self._tokenizer = self._mx = None
        free_mlx_memory()

    # ------------------------------------------------------------------ inference
    def _encode_mlx(self, batch: list[str]) -> np.ndarray:
        mx = self._mx
        x = self._tokenizer.batch_encode_plus(
            batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="mlx"
        )
        h = self._model(x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        e = h[:, -1, :].astype(mx.float32)           # last-token pooling (left padding)
        e = e / mx.linalg.norm(e, axis=1, keepdims=True)
        mx.eval(e)
        return np.array(e)

    def _encode(self, batch: list[str]) -> np.ndarray:
        if self.embed_fn is not None:
            return np.asarray(self.embed_fn(batch), dtype=np.float32)
        if self.backend == "sentence_transformers":
            return np.asarray(self._model.encode(batch, normalize_embeddings=True), dtype=np.float32)
        try:
            return self._encode_mlx(batch)
        except RuntimeError as exc:
            if "metal" in str(exc).lower():          # sandboxed / no GPU -> MLX CPU
                self._mx.set_default_device(self._mx.cpu)
                return self._encode_mlx(batch)
            raise

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised float32 embeddings, one row per input text, in input order."""
        texts = [str(t).strip() for t in texts]
        if not texts:
            return np.empty((0, self.dim or 1024), dtype=np.float32)
        uniq = list(dict.fromkeys(texts))
        missing = [t for t in uniq if t not in self._cache]
        self.stats["requested"] += len(uniq)
        self.stats["cache_hits"] += len(uniq) - len(missing)
        if missing:
            self.ensure_ready()
            t0 = time.time()
            missing.sort(key=len)
            for i in range(0, len(missing), self.batch_size):
                batch = missing[i : i + self.batch_size]
                vecs = self._encode(batch)
                vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                for t, v in zip(batch, vecs):
                    self._cache[t] = v.astype(np.float16)
                self.stats["batches"] += 1
            self.stats["computed"] += len(missing)
            self.stats["seconds"] += time.time() - t0
            self._save_cache()
        out = np.vstack([self._cache[t] for t in texts]).astype(np.float32)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        self.dim = out.shape[1]
        return out

    # ------------------------------------------------------------------ convenience
    @staticmethod
    def compute_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if a.size == 0 or b.size == 0:
            return np.empty((0, 0), dtype=np.float32)
        return a @ b.T

    def find_best_matches(self, queries: Sequence[str], references: Sequence[str]) -> list[dict]:
        """Best reference for each query (+ margin to the runner-up)."""
        refs = list(dict.fromkeys(str(r).strip() for r in references if str(r).strip()))
        qs = [str(q).strip() for q in queries]
        if not qs or not refs:
            return []
        sim = self.compute_similarity(self.embed(qs), self.embed(refs))
        out = []
        for i, q in enumerate(qs):
            order = np.argsort(-sim[i])
            best = float(sim[i, order[0]])
            second = float(sim[i, order[1]]) if len(order) > 1 else 0.0
            out.append({"query": q, "candidate": refs[order[0]], "score": round(best, 4), "margin": round(best - second, 4)})
        return out
