"""Qwen-assisted semantic profiler for SENSE.

Qwen proposes semantic interpretations, canonical category aliases and ordinal
orders. Every proposed mapping is checked against values actually present in
the input DataFrame before it can be consumed by the Consistency Engine.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import pandas as pd

try:
    from consistency.utils import parse_formatted_number
except ImportError:
    from ..consistency.utils import parse_formatted_number

try:
    from config import (
        SEMANTIC_LLM_BACKEND,
        SEMANTIC_LLM_LOAD_IN_4BIT,
        SEMANTIC_LLM_MAX_MODEL_CALLS,
        SEMANTIC_LLM_MAX_NEW_TOKENS,
        SEMANTIC_LLM_MODEL_CUDA,
        SEMANTIC_LLM_MODEL_MLX,
    )
except ImportError:
    SEMANTIC_LLM_BACKEND = "auto"
    SEMANTIC_LLM_LOAD_IN_4BIT = True
    SEMANTIC_LLM_MAX_MODEL_CALLS = 16
    SEMANTIC_LLM_MAX_NEW_TOKENS = 384
    SEMANTIC_LLM_MODEL_CUDA = "Qwen/Qwen2.5-3B-Instruct"
    SEMANTIC_LLM_MODEL_MLX = "mlx-community/Qwen2.5-3B-Instruct-4bit"


class SemanticProfiler:
    SCALES = {"nominal", "ordinal", "interval", "ratio", "unknown"}
    REPRESENTATIONS = {
        "numeric", "numeric_string", "formatted_numeric_string", "datetime",
        "datetime_string", "categorical_string", "boolean", "free_text",
        "mixed", "unknown",
    }
    TRAINING_ROLES = {
        "feature", "target", "identifier", "administrative",
        "auxiliary_text", "target_leakage", "unknown",
    }
    EXCLUDED_ROLES = {"identifier", "administrative", "auxiliary_text", "target_leakage"}

    def __init__(
        self,
        sample_size: int = 60,
        batch_size: int = 6,
        model_name: str | None = None,
        backend: str = SEMANTIC_LLM_BACKEND,
        max_new_tokens: int = SEMANTIC_LLM_MAX_NEW_TOKENS,
        random_state: int = 42,
        load_in_4bit: bool = SEMANTIC_LLM_LOAD_IN_4BIT,
        max_value_chars: int = 120,
        max_input_tokens: int = 8192,
        max_categories_for_mapping: int = 80,
        canonicalization_batch_size: int = 120,
        canonicalization_anchor_count: int = 25,
        max_categories_to_canonicalize: int = 120,
        max_model_calls: int = SEMANTIC_LLM_MAX_MODEL_CALLS,
        enable_high_cardinality_qwen_mapping: bool = False,
        model=None,
        tokenizer=None,
    ):
        backend = str(backend).lower().strip()
        if backend not in {"auto", "cuda", "mlx"}:
            raise ValueError("backend must be 'auto', 'cuda', or 'mlx'")
        for name, value in {
            "sample_size": sample_size,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "max_value_chars": max_value_chars,
            "max_input_tokens": max_input_tokens,
            "max_categories_for_mapping": max_categories_for_mapping,
            "canonicalization_batch_size": canonicalization_batch_size,
            "canonicalization_anchor_count": canonicalization_anchor_count,
            "max_categories_to_canonicalize": max_categories_to_canonicalize,
            "max_model_calls": max_model_calls,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.sample_size = sample_size
        self.batch_size = batch_size
        self.backend = backend
        self._explicit_model_name = model_name
        self.model_name = model_name or (
            SEMANTIC_LLM_MODEL_MLX if backend == "mlx" else SEMANTIC_LLM_MODEL_CUDA
        )
        self.max_new_tokens = max_new_tokens
        self.random_state = random_state
        self.load_in_4bit = bool(load_in_4bit)
        self.max_value_chars = max_value_chars
        self.max_input_tokens = max_input_tokens
        self.max_categories_for_mapping = max_categories_for_mapping
        self.canonicalization_batch_size = canonicalization_batch_size
        self.canonicalization_anchor_count = canonicalization_anchor_count
        self.max_categories_to_canonicalize = max_categories_to_canonicalize
        self.max_model_calls = max_model_calls
        self.enable_high_cardinality_qwen_mapping = bool(enable_high_cardinality_qwen_mapping)
        self.model_calls_ = 0
        self._response_cache = {}
        self.canonicalization_reports_ = []
        self._model = model
        self._tokenizer = tokenizer
        self._torch = None
        self._mlx_generate = None
        self._active_backend = None
        self.loading_warnings_ = []
        self.quantization_used_ = None
        if (model is None) != (tokenizer is None):
            raise ValueError("Pass both model and tokenizer, or neither.")

    def _resolve_backend(self) -> str:
        if self.backend in {"cuda", "mlx"}:
            return self.backend
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        try:
            import mlx_lm  # noqa: F401
            return "mlx"
        except ImportError:
            pass
        raise RuntimeError(
            "Qwen inference requires either a CUDA GPU (PyTorch + 4-bit bitsandbytes) "
            "or Apple Silicon MLX (`pip install mlx-lm`)."
        )

    def _load_model(self):
        if self._model is not None:
            if self._active_backend is None:
                # Preloaded model: assume PyTorch/transformers unless mlx_lm is active
                self._active_backend = "cuda"
            if self._active_backend == "cuda":
                if self._torch is None:
                    import torch
                    self._torch = torch
                if hasattr(self._model, "eval"):
                    self._model.eval()
            return

        resolved = self._resolve_backend()
        self._active_backend = resolved
        if not self._explicit_model_name:
            self.model_name = SEMANTIC_LLM_MODEL_MLX if resolved == "mlx" else SEMANTIC_LLM_MODEL_CUDA

        if resolved == "mlx":
            try:
                from mlx_lm import generate, load
            except ImportError as exc:
                raise RuntimeError(
                    "MLX backend selected but `mlx_lm` is not installed. Run: pip install mlx-lm"
                ) from exc
            self._model, self._tokenizer = load(self.model_name)
            self._mlx_generate = generate
            self.quantization_used_ = "mlx"
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = torch.cuda.is_available()
        if not has_cuda:
            raise RuntimeError(
                "CUDA backend selected, but no CUDA GPU is available. "
                "Select a Colab T4 GPU or use backend='mlx' on Apple Silicon."
            )
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if free_bytes < 4 * 1024**3:
            raise RuntimeError(
                f"Only {free_bytes / 1024**3:.1f} GiB of GPU memory is free; "
                "SENSE requires at least 4 GiB free before loading 4-bit Qwen. "
                "Restart the Colab runtime and avoid loading another model first."
            )
        # Fail safely before downloading model files if quantized loading is not
        # available. Never silently allocate a full FP16/FP32 3B model.
        if not self.load_in_4bit:
            raise RuntimeError(
                "Full-precision Qwen loading is disabled by the safe default. "
                "Use a working 4-bit bitsandbytes runtime or inject a preloaded model."
            )
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except Exception as exc:
            raise RuntimeError(
                "4-bit bitsandbytes is not importable. SENSE stopped before downloading "
                "the model or allocating model memory. Restart Colab and verify the "
                f"bitsandbytes/PyTorch/CUDA combination. Details: {type(exc).__name__}: {exc}"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # Keep the quantized model on the GPU; do not let device_map='auto'
        # silently offload large weight blocks into scarce Colab system RAM.
        base_args = {"device_map": {"": 0}, "low_cpu_mem_usage": True}
        try:
            quant_args = dict(base_args)
            quant_args["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            quant_args["dtype"] = torch.float16
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **quant_args)
            self.quantization_used_ = "4-bit"
        except Exception as exc:
            raise RuntimeError(
                "SENSE stopped before allocating an unquantized Qwen model. "
                "The current runtime could not load 4-bit bitsandbytes. "
                "Restart Colab, verify the CUDA/PyTorch/bitsandbytes combination, "
                "or run the CPU-only tests without loading Qwen. Original error: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        self._model.eval()
        self._torch = torch

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Parse a JSON object, with a conservative repair fallback.

        Repair is syntax recovery only. The caller still validates the required
        top-level schema and exact column IDs; repaired/incomplete semantics are
        never silently accepted as complete.
        """
        text = re.sub(r"^```(?:json)?\s*", "", str(text).strip(), flags=re.I)
        text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        if start < 0:
            raise ValueError(f"Qwen response did not contain a JSON object: {text[:500]}")
        candidate = text[start:]
        try:
            result, _ = json.JSONDecoder().raw_decode(candidate)
        except json.JSONDecodeError as strict_error:
            try:
                from json_repair import repair_json
                result = repair_json(candidate, return_objects=True)
            except Exception as repair_error:
                raise ValueError(
                    f"Qwen response was not valid/recoverable JSON: {text[:700]}"
                ) from repair_error
            if not isinstance(result, dict):
                raise ValueError("Repaired Qwen response is not a JSON object") from strict_error
        if not isinstance(result, dict):
            raise ValueError("Qwen response must be a JSON object")
        return result

    def _generate_json(self, system_text: str, payload: dict) -> dict:
        cache_key = json.dumps([system_text, payload], ensure_ascii=False, sort_keys=True, default=str)
        if cache_key in self._response_cache:
            return self._response_cache[cache_key]
        if self.model_calls_ >= self.max_model_calls:
            raise RuntimeError(
                f"SENSE reached its configured model-call limit ({self.max_model_calls}). "
                "Remaining semantic work is reported as incomplete rather than launching more inference."
            )
        self._load_model()
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{system_text}\n\n{json.dumps(payload, ensure_ascii=False, default=str)}"

        if self._active_backend == "mlx":
            if hasattr(self._tokenizer, "encode"):
                length = len(self._tokenizer.encode(prompt))
                if length > self.max_input_tokens:
                    raise ValueError(f"Prompt has {length} tokens; limit is {self.max_input_tokens}")
            self.model_calls_ += 1
            decoded = self._mlx_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=self.max_new_tokens,
                verbose=False,
            )
            result = self._extract_json(decoded)
            self._response_cache[cache_key] = result
            return result

        inputs = self._tokenizer(prompt, return_tensors="pt")
        length = inputs["input_ids"].shape[-1]
        if length > self.max_input_tokens:
            raise ValueError(f"Prompt has {length} tokens; limit is {self.max_input_tokens}")
        device = self._model.get_input_embeddings().weight.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        pad = self._tokenizer.pad_token_id
        if pad is None:
            pad = self._tokenizer.eos_token_id
        with self._torch.inference_mode():
            self.model_calls_ += 1
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        decoded = self._tokenizer.decode(output[0][length:], skip_special_tokens=True)
        result = self._extract_json(decoded)
        self._response_cache[cache_key] = result
        return result

    def _request_columns(self, system_text: str, payload: dict, stage: str) -> list:
        """Request and validate one complete columns list, retrying once.

        A valid JSON object with the wrong shape is a model-contract failure,
        not a successful inference. A retry gets explicit schema correction
        instructions; callers may then split the batch if it still fails.
        """
        expected = {int(item["column_id"]) for item in payload["columns"]}
        last_problem = None
        for attempt in range(2):
            prompt = system_text
            if attempt:
                prompt += (
                    "\n\nSCHEMA RETRY: Your previous response did not satisfy the "
                    "required output contract. Return ONLY one JSON object with the "
                    "top-level key \"columns\". Its value must be a list containing "
                    "exactly one object for each requested column_id. Do not add prose, "
                    "markdown fences, alternative keys, or omit any IDs."
                )
            try:
                response = self._generate_json(prompt, payload)
            except (ValueError, json.JSONDecodeError) as exc:
                last_problem = f"generation/parsing failure: {exc}"
                continue
            rows = response.get("columns") if isinstance(response, dict) else None
            if isinstance(rows, list):
                found = []
                valid = True
                for item in rows:
                    if not isinstance(item, dict):
                        valid = False
                        break
                    try:
                        found.append(int(item.get("column_id", -1)))
                    except (TypeError, ValueError):
                        valid = False
                        break
                required_fields = (
                    ("semantic_concept", "expected_value_kind")
                    if stage == "header"
                    else ("semantic_type", "measurement_scale", "representation", "training_role")
                )
                missing_fields = []
                if valid:
                    for item in rows:
                        absent = [
                            field for field in required_fields
                            if field not in item or item[field] is None or str(item[field]).strip() == ""
                        ]
                        if absent:
                            missing_fields.append({"column_id": item.get("column_id"), "fields": absent})
                if valid and len(found) == len(expected) and set(found) == expected and not missing_fields:
                    return rows
                last_problem = (
                    f"expected column IDs {sorted(expected)}, received {found}; "
                    f"missing required fields={missing_fields}; "
                    f"response keys={list(response.keys())}"
                )
            else:
                keys = list(response.keys()) if isinstance(response, dict) else type(response).__name__
                last_problem = f"missing/non-list 'columns'; response keys/type={keys}"
        raise ValueError(f"Qwen {stage} response violated the output contract after retry: {last_problem}")

    def _infer_header_batch_recursive(self, payload):
        try:
            rows = self._request_columns(self._header_prompt(), payload, "header")
            found = {}
            expected = {int(item["column_id"]) for item in payload["columns"]}
            for item in rows:
                cid = int(item["column_id"])
                found[cid] = {
                    "semantic_concept": str(item.get("semantic_concept", "unknown")),
                    "expected_value_kind": str(item.get("expected_value_kind", "unknown")).lower(),
                }
            if set(found) != expected:
                raise ValueError(f"Qwen header response omitted IDs: {sorted(expected - set(found))}")
            return found
        except (ValueError, json.JSONDecodeError):
            columns = payload["columns"]
            if len(columns) == 1:
                raise
            mid = len(columns) // 2
            return {
                **self._infer_header_batch_recursive(dict(payload, columns=columns[:mid])),
                **self._infer_header_batch_recursive(dict(payload, columns=columns[mid:])),
            }

    @staticmethod
    def _json_safe(value: Any):
        if value is None:
            return None
        try:
            missing = pd.isna(value)
            if not hasattr(missing, "__len__") and bool(missing):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                pass
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _column_context(self, df, column, schema_profile, statistical_profile):
        context = {"column": str(column), "pandas_dtype": str(df[column].dtype)}
        for frame, keys, label in (
            (schema_profile, ["missing_count", "missing_percentage", "unique_count", "unique_percentage"], "schema"),
            (statistical_profile, ["data_kind", "category_count", "top_category", "top_category_percentage", "mean", "median", "minimum", "maximum"], "statistics"),
        ):
            if isinstance(frame, pd.DataFrame) and "column" in frame.columns:
                match = frame.loc[frame["column"] == column]
                if not match.empty:
                    row = match.iloc[0]
                    context[label] = {
                        key: self._json_safe(row[key])
                        for key in keys if key in frame.columns
                    }
        return context

    @staticmethod
    def _header_prompt():
        return (
            "Interpret each tabular column name from its full wording. Return a concise "
            "semantic concept such as annual_compensation, country, education_level, "
            "experience_band, timestamp, currency_code, job_title or industry. This is "
            "the meaning of the field, NOT its measurement scale and NOT its pandas dtype. "
            "A numeric quantity may be stored as text. Return JSON only: "
            "{\"columns\":[{\"column_id\":0,\"semantic_concept\":\"...\","
            "\"expected_value_kind\":\"quantitative|categorical|temporal|free_text|identifier|unknown\"}]}"
        )

    @staticmethod
    def _sample_prompt():
        return (
            "You are a semantic data profiler. Interpret columns using their full name, "
            "header interpretation, dtype, profiling evidence, task prompt and observed "
            "values. Return one JSON result for every column_id.\n\n"
            "IMPORTANT DISTINCTIONS:\n"
            "1. semantic_type is the field's meaning/concept (e.g. annual_compensation, "
            "country, education_level, experience_band, currency_code, job_title). It is "
            "NOT nominal/ordinal/ratio and must not simply repeat measurement_scale.\n"
            "2. measurement_scale: nominal=unordered labels; ordinal=ordered levels/bands; "
            "interval=numeric differences with arbitrary zero; ratio=numeric meaningful zero.\n"
            "3. representation describes storage: numeric, numeric_string, "
            "formatted_numeric_string, datetime, datetime_string, categorical_string, "
            "boolean, free_text, mixed, unknown. Values like '55,000' are formatted_numeric_string.\n"
            "4. training_role: feature, target, identifier, administrative, auxiliary_text, "
            "target_leakage, unknown. Only the exact selected target column may be target. "
            "Currency is meaningful feature context for an amount and is not a record ID. "
            "Country, region, city, industry, job title, age bands, experience bands, "
            "education and demographics can be predictive features. Do not exclude them "
            "merely because they are nominal or text. Use identifier only for actual record "
            "keys. Use auxiliary_text only for optional clarification/comment fields.\n"
            "5. If categorical values express a genuine order (age ranges, years-of-experience "
            "ranges, education levels), use ordinal and give ordinal_categories in ascending "
            "order. Include every observed category exactly once. If no defensible total order "
            "exists, do not invent one; use nominal and return [].\n"
            "6. For low-cardinality categorical columns, propose canonical_mapping only for "
            "true aliases/formatting variants with the same meaning. Mapping keys and values "
            "must be exact observed values, and every target must be one of the observed "
            "values. Do not merge distinct concepts or aggregate a region into a country. "
            "Choose the clearest, most common observed spelling as canonical. For example, "
            "US/USA/U.S. can map to an observed 'United States'. For columns with many "
            "categories, leave this field empty; a separate bounded batched pass will handle them.\n"
            "7. reasoning is a brief human-readable explanation, not an instruction for code.\n\n"
            "Return JSON only in this exact shape: {\"columns\":[{\"column_id\":0,"
            "\"semantic_type\":\"...\",\"measurement_scale\":\"nominal|ordinal|interval|ratio|unknown\","
            "\"representation\":\"numeric|numeric_string|formatted_numeric_string|datetime|datetime_string|categorical_string|boolean|free_text|mixed|unknown\","
            "\"training_role\":\"feature|target|identifier|administrative|auxiliary_text|target_leakage|unknown\","
            "\"ordinal_categories\":[],\"canonical_mapping\":{},\"reasoning\":\"...\"}]}"
        )

    @staticmethod
    def _unique_values(series):
        values = []
        seen = set()
        for value in series.dropna().tolist():
            safe = SemanticProfiler._json_safe(value)
            key = (type(safe).__name__, repr(safe))
            if key not in seen:
                seen.add(key)
                values.append(safe)
        return values

    def _make_sample_payload(self, df, columns, header_results, sample, schema_profile, statistical_profile, user_prompt, target_column):
        payload_columns = []
        for cid, col in columns:
            values = [self._json_safe(v) for v in sample[col].tolist()]
            uniques = self._unique_values(df[col])
            category_evidence = None
            if len(uniques) <= self.max_categories_for_mapping:
                try:
                    counts = df[col].value_counts(dropna=True)
                    category_evidence = [
                        {"value": self._json_safe(k), "count": int(v)}
                        for k, v in counts.items()
                    ]
                except (TypeError, ValueError):
                    category_evidence = [{"value": v, "count": None} for v in uniques]
            payload_columns.append({
                "column_id": cid,
                "column_name": str(col),
                "header_interpretation": {"semantic_concept": "infer_from_full_column_name", "expected_value_kind": "infer_from_values"},
                "profile_evidence": self._column_context(df, col, schema_profile, statistical_profile),
                "sampled_values": values,
                "observed_categories": category_evidence,
                "observed_category_count": len(uniques),
            })
        return {
            "task_prompt": user_prompt,
            "selected_target_column": str(target_column) if target_column is not None else None,
            "columns": payload_columns,
        }

    @staticmethod
    def _mapping_validate(raw, observed):
        if not isinstance(raw, dict):
            return {}, "none"
        observed_by_key = {str(v): v for v in observed}
        valid = {}
        invalid = False
        for key, target in raw.items():
            skey, starget = str(key), str(target)
            if skey not in observed_by_key or starget not in observed_by_key:
                invalid = True
                continue
            # Only allow genuine many-to-one aliases; identity pairs add no value.
            if skey != starget:
                valid[observed_by_key[skey]] = observed_by_key[starget]
        status = "validated" if valid and not invalid else (
            "partially_validated" if valid else ("invalid_proposals_removed" if invalid else "none")
        )
        return valid, status

    @staticmethod
    def _ordinal_validate(raw, observed, scale):
        if scale != "ordinal":
            return [], "not_applicable", {}
        if not isinstance(raw, list) or not raw:
            return [], "review_required", {}
        observed_map = {str(v): v for v in observed}
        ordered = []
        seen = set()
        for item in raw:
            key = str(item)
            if key in observed_map and key not in seen:
                ordered.append(observed_map[key])
                seen.add(key)
        if len(ordered) == len(observed) and len(seen) == len(observed):
            mapping = {str(value): rank for rank, value in enumerate(ordered)}
            return ordered, "complete", mapping
        return ordered, "review_required", {}

    def _infer_high_cardinality_mapping(self, df, column, semantic_type):
        """Ask Qwen to canonicalize distinct labels in bounded batches.

        Every batch sees globally frequent observed labels as canonical
        candidates, allowing aliases in later batches to map to the same
        representative. No hand-written domain alias dictionary is used.
        """
        try:
            counts = df[column].value_counts(dropna=True)
        except (TypeError, ValueError):
            return {}, {
                "processed": 0, "total": 0, "batches": 0,
                "status": "unsupported_unhashable_categories",
            }
        values = [v for v in counts.index.tolist() if isinstance(v, str)]
        if not values:
            return {}, {"processed": 0, "total": 0, "batches": 0, "status": "not_applicable"}
        total = len(values)
        selected = values[:self.max_categories_to_canonicalize]
        anchors = values[:self.canonicalization_anchor_count]
        mapping = {}
        batch_count = 0
        for start in range(0, len(selected), self.canonicalization_batch_size):
            chunk = selected[start:start + self.canonicalization_batch_size]
            payload = {
                "column_name": str(column),
                "semantic_concept": semantic_type,
                "task": "Identify only equivalent category labels and formatting/spelling variants.",
                "canonical_candidates": [
                    {"value": str(v)[:self.max_value_chars], "count": int(counts.loc[v])}
                    for v in anchors
                ],
                "categories_to_review": [
                    {"value": str(v)[:self.max_value_chars], "count": int(counts.loc[v])}
                    for v in chunk
                ],
                "allowed_output_values": list(dict.fromkeys(str(v) for v in (anchors + chunk))),
            }
            system = (
                "You are a conservative category-equivalence resolver. Return JSON only in this schema: "
                "{\"mappings\":[{\"source\":\"exact observed value\",\"canonical\":\"exact observed value\"}]}. "
                "Map a source only when it denotes exactly the same category as the canonical value, "
                "including abbreviations, casing, punctuation, whitespace and spelling variants. "
                "Prefer the clearest common observed spelling from canonical_candidates. Both source "
                "and canonical MUST be exact values from the supplied allowed_output_values. Do not "
                "invent labels. Do not merge related but distinct entities, geographic subdivisions "
                "into sovereign countries, job levels, specialities, industries, or different concepts. "
                "Do not return identity mappings. Leave uncertain values unmapped. Return an empty "
                "mappings list when no safe equivalences exist."
            )
            response = None
            for attempt in range(2):
                try:
                    response = self._generate_json(
                        system if not attempt else system + " Previous response was invalid. Return only the required JSON object.",
                        payload,
                    )
                    if isinstance(response.get("mappings"), list):
                        break
                    response = None
                except RuntimeError as exc:
                    if "model-call limit" in str(exc):
                        report = {"processed": len(selected), "total": total, "batches": batch_count,
                                  "status": "model_call_budget_reached"}
                        return mapping, report
                    response = None
                except (ValueError, json.JSONDecodeError):
                    response = None
            batch_count += 1
            if response is None:
                continue
            allowed = set(values)
            for item in response["mappings"]:
                if not isinstance(item, dict):
                    continue
                source, canonical = item.get("source"), item.get("canonical")
                if isinstance(source, str) and isinstance(canonical, str):
                    if source in allowed and canonical in allowed and source != canonical:
                        mapping[source] = canonical
        report = {
            "processed": len(selected), "total": total, "batches": batch_count,
            "status": "complete" if len(selected) == total else "partial_category_limit",
        }
        return mapping, report

    def _infer_batch(self, batch_payload, target_column):
        raw_columns = self._request_columns(self._sample_prompt(), batch_payload, "sample")
        expected = {item["column_id"] for item in batch_payload["columns"]}
        results = {}
        payload_by_id = {x["column_id"]: x for x in batch_payload["columns"]}
        for raw in raw_columns:
            if not isinstance(raw, dict):
                raise ValueError("Each Qwen column result must be an object")
            cid = int(raw.get("column_id", -1))
            if cid not in expected or cid in results:
                raise ValueError(f"Unexpected/duplicate column_id {cid}")
            scale = str(raw.get("measurement_scale", "unknown")).strip().lower()
            if scale not in self.SCALES:
                scale = "unknown"
            rep = str(raw.get("representation", "unknown")).strip().lower()
            if rep not in self.REPRESENTATIONS:
                rep = "unknown"
            role = str(raw.get("training_role", "unknown")).strip().lower().replace(" ", "_")
            if role not in self.TRAINING_ROLES:
                role = "unknown"
            # The selected target is the single source of truth. Qwen cannot
            # nominate another target or silently change the user's selection.
            column_name = payload_by_id[cid]["column_name"]
            is_target = target_column is not None and column_name == str(target_column)
            if is_target:
                role = "target"
            elif role == "target":
                role = "feature"

            concept = str(raw.get("semantic_type", "unknown")).strip().lower()
            concept = re.sub(r"[^a-z0-9_ -]+", "", concept).strip().replace(" ", "_") or "unknown"
            if concept in {"nominal", "categorical", "ordinal", "quantitative", "interval", "ratio"}:
                # Prevent scale labels from masquerading as semantic concepts.
                if rep in {"numeric", "numeric_string", "formatted_numeric_string"}:
                    concept = "quantitative_measure"
                elif rep in {"datetime", "datetime_string"}:
                    concept = "temporal_value"
                else:
                    concept = "categorical_attribute"
            observed = payload_by_id[cid].get("observed_categories")
            observed_values = [x["value"] for x in observed] if observed is not None else []
            mapping, mapping_status = self._mapping_validate(raw.get("canonical_mapping", {}), observed_values)
            ordinal, ordinal_status, ordinal_mapping = self._ordinal_validate(
                raw.get("ordinal_categories", []), observed_values, scale
            )
            reasoning = str(raw.get("reasoning", "")).strip()
            results[cid] = {
                "semantic_type": concept,
                "measurement_scale": scale,
                "representation": rep,
                "training_role": role,
                "is_target": bool(is_target),
                "target_resolution": "explicit" if is_target else None,
                "ordinal_categories": ordinal if ordinal else None,
                "ordinal_mapping": ordinal_mapping if ordinal_mapping else None,
                "ordinal_mapping_status": ordinal_status,
                "canonical_mapping": mapping,
                "canonical_mapping_status": mapping_status,
                "reasoning": reasoning,
            }
        if expected != set(results):
            missing = sorted(expected - set(results))
            raise ValueError(f"Qwen omitted column IDs: {missing}")
        return results

    def _infer_batch_recursive(self, batch_payload, target_column):
        try:
            return self._infer_batch(batch_payload, target_column)
        except (ValueError, json.JSONDecodeError):
            columns = batch_payload["columns"]
            if len(columns) == 1:
                raise
            mid = len(columns) // 2
            left_payload = dict(batch_payload, columns=columns[:mid])
            right_payload = dict(batch_payload, columns=columns[mid:])
            return {
                **self._infer_batch_recursive(left_payload, target_column),
                **self._infer_batch_recursive(right_payload, target_column),
            }

    @staticmethod
    def _parse_range_band(value: str) -> tuple[float, float] | None:
        """Extract sortable (low, high) numeric bounds from range/band strings."""
        text = str(value).strip().lower()
        if not text:
            return None
        # Exclude date-like strings such as 4/27/2021 or 2021-04-27
        if re.search(r"\d+[/-]\d+[/-]\d+", text) or re.search(r"\d{1,2}:\d{2}", text):
            return None
        range_match = re.search(
            r"([+-]?\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*([+-]?\d+(?:\.\d+)?)",
            text,
        )
        if range_match:
            lo, hi = float(range_match.group(1)), float(range_match.group(2))
            return (min(lo, hi), max(lo, hi))
        num_match = re.search(r"([+-]?\d+(?:\.\d+)?)", text)
        if not num_match:
            return None
        val = float(num_match.group(1))
        if re.search(r"\b(under|below|less|fewer)\b|<|≤", text):
            return (float("-inf"), val)
        if re.search(r"\b(over|above|more|plus|greater)\b|\+|≥|>", text):
            return (val, float("inf"))
        return None

    @staticmethod
    def _is_index_like_column(df: pd.DataFrame, column: str, is_target: bool) -> bool:
        """Detect unnamed index columns or strict 0..N-1 / 1..N row counters."""
        if is_target:
            return False
        name = str(column).strip()
        if re.match(r"^unnamed:\s*\d+$", name, re.IGNORECASE):
            return True
        s = df[column]
        if len(s) >= 20 and pd.api.types.is_integer_dtype(s) and s.notna().all():
            if s.nunique() == len(s):
                arr = s.to_numpy()
                if arr[0] in (0, 1) and (arr == (arr[0] + pd.RangeIndex(len(s)).to_numpy())).all():
                    return True
        return False

    def _reconcile_with_data(self, df: pd.DataFrame, column: str, inferred: dict) -> dict:
        """Validate LLM-inferred metadata against deterministic DataFrame facts."""
        r = dict(inferred)
        s = df[column]
        is_target = bool(r.get("is_target", False))

        if self._is_index_like_column(df, column, is_target):
            r["training_role"] = "identifier"

        # 1. Native numeric columns must never be misclassified as categorical_string.
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            r["representation"] = "numeric"
            if r.get("measurement_scale") not in {"interval", "ratio"}:
                r["measurement_scale"] = "ratio"
            r["canonical_mapping"] = {}
            r["canonical_mapping_status"] = "not_applicable"
            r["ordinal_categories"] = None
            r["ordinal_mapping"] = None
            r["ordinal_mapping_status"] = "not_applicable"
            return r

        # 2. String/object columns: check formatted numbers and ordered range bands.
        non_null = s.dropna()
        if non_null.empty:
            return r

        sample_vals = non_null.iloc[: min(len(non_null), 2000)]
        parsed_nums = [parse_formatted_number(v) for v in sample_vals]
        num_rate = sum(1 for x in parsed_nums if not math.isnan(x) and math.isfinite(x)) / len(parsed_nums)
        if num_rate >= 0.80:
            r["representation"] = "formatted_numeric_string"
            if r.get("measurement_scale") not in {"interval", "ratio"}:
                r["measurement_scale"] = "ratio"
            r["canonical_mapping"] = {}
            r["canonical_mapping_status"] = "not_applicable"
            r["ordinal_categories"] = None
            r["ordinal_mapping"] = None
            r["ordinal_mapping_status"] = "not_applicable"
            return r

        try:
            uniques = [str(v) for v in non_null.unique().tolist()]
        except TypeError:
            uniques = []
        # Detect narrative/free-text fields (high uniqueness + multi-word prose)
        # so they are not exploded into hundreds of sparse one-hot columns.
        if len(non_null) >= 50:
            str_sample = [str(v) for v in sample_vals]
            avg_tokens = sum(len(s_val.split()) for s_val in str_sample) / len(str_sample)
            avg_len = sum(len(s_val) for s_val in str_sample) / len(str_sample)
            unique_ratio = len(uniques) / len(non_null) if uniques else 0.0
            if unique_ratio > 0.70 and (avg_tokens >= 4.0 or avg_len >= 30.0):
                r["representation"] = "free_text"
                r["measurement_scale"] = "nominal"
                if len(non_null) / len(s) < 0.50:
                    r["training_role"] = "auxiliary_text"
                return r
        if 2 <= len(uniques) <= 50:
            parsed_bands = [(u, self._parse_range_band(u)) for u in uniques]
            matched = [(u, b) for u, b in parsed_bands if b is not None]
            if len(matched) / len(uniques) >= 0.80:
                ordered = [
                    u for u, _ in sorted(
                        parsed_bands,
                        key=lambda item: item[1] if item[1] is not None else (float("inf"), float("inf")),
                    )
                ]
                r["representation"] = "categorical_string"
                r["measurement_scale"] = "ordinal"
                r["ordinal_categories"] = ordered
                r["ordinal_mapping"] = {val: idx for idx, val in enumerate(ordered)}
                r["ordinal_mapping_status"] = "complete"
                r["canonical_mapping"] = {}
                r["canonical_mapping_status"] = "not_applicable"
                return r

            # Reject bogus datetime labels on low-cardinality categorical strings (e.g. "Morning", "Evening")
            if r.get("representation") in {"datetime", "datetime_string"}:
                dt_rate = float(pd.to_datetime(sample_vals, errors="coerce", format="mixed").notna().mean())
                if dt_rate < 0.50:
                    r["representation"] = "categorical_string"
                    if r.get("measurement_scale") not in {"nominal", "ordinal"}:
                        r["measurement_scale"] = "nominal"
                    return r

        return r

    def profile(
        self,
        df: pd.DataFrame,
        schema_profile: pd.DataFrame | None = None,
        statistical_profile: pd.DataFrame | None = None,
        user_prompt: str | None = None,
        target_column=None,
    ) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if df.columns.duplicated().any():
            raise ValueError("DataFrame column names must be unique")
        if df.empty or len(df.columns) == 0:
            raise ValueError("Cannot semantically profile an empty DataFrame")
        if target_column is not None and target_column not in df.columns:
            raise ValueError(f"Target column {target_column!r} is not present")
        if schema_profile is not None and (not isinstance(schema_profile, pd.DataFrame) or "column" not in schema_profile.columns):
            raise TypeError("schema_profile must be a DataFrame containing a 'column' column")
        if statistical_profile is not None and (not isinstance(statistical_profile, pd.DataFrame) or "column" not in statistical_profile.columns):
            raise TypeError("statistical_profile must be a DataFrame containing a 'column' column")

        columns = list(enumerate(df.columns))
        # One semantic pass per batch: the full header, sampled values and local
        # profile evidence are interpreted together. This replaces the previous
        # separate header pass plus sample pass.
        header_results = {
            cid: {"semantic_concept": "inferred_in_semantic_pass", "expected_value_kind": "inferred"}
            for cid, _ in columns
        }
        self.canonicalization_reports_ = []

        sample = df if len(df) <= self.sample_size else df.sample(
            n=self.sample_size, random_state=self.random_state
        )
        sample_payload = self._make_sample_payload(
            df, columns, header_results, sample, schema_profile,
            statistical_profile, user_prompt, target_column
        )
        result_map = {}
        for start in range(0, len(columns), self.batch_size):
            batch_cols = columns[start:start + self.batch_size]
            ids = {cid for cid, _ in batch_cols}
            payload = dict(sample_payload, columns=[c for c in sample_payload["columns"] if c["column_id"] in ids])
            result_map.update(self._infer_batch_recursive(payload, target_column))

        # High-cardinality equivalence resolution is delegated to the embedding-
        # assisted ConsistencyEngine. This avoids spending Qwen calls before cosine
        # similarity has shortlisted genuinely plausible aliases.
        for cid, column in columns:
            if not self.enable_high_cardinality_qwen_mapping:
                break
            inferred = result_map[cid]
            if inferred["measurement_scale"] == "nominal" and inferred["representation"] in {"categorical_string", "boolean"}:
                try:
                    unique_count = int(df[column].nunique(dropna=True))
                except (TypeError, ValueError):
                    unique_count = int(df[column].dropna().map(repr).nunique())
                if unique_count > self.max_categories_for_mapping:
                    extra_mapping, report = self._infer_high_cardinality_mapping(
                        df, column, inferred["semantic_type"]
                    )
                    inferred["canonical_mapping"].update(extra_mapping)
                    inferred["canonical_mapping_status"] = (
                        "validated_batched" if extra_mapping and report["status"] == "complete"
                        else "partially_validated_batched" if extra_mapping
                        else report["status"]
                    )
                    self.canonicalization_reports_.append({"column": column, **report,
                                                           "mapping_count": len(extra_mapping)})

        rows = []
        for cid, column in columns:
            r = self._reconcile_with_data(df, column, result_map[cid])
            role = r["training_role"]
            try:
                unique_count = int(df[column].nunique(dropna=True))
            except (TypeError, ValueError):
                unique_count = int(df[column].dropna().map(repr).nunique())
            non_missing = int(df[column].notna().sum())
            # A high-cardinality label is not automatically an identifier. If
            # Qwen overuses that role for a real-world attribute, retain it as
            # a feature unless it is effectively unique or semantically an ID.
            if role == "identifier" and non_missing:
                uniqueness = unique_count / non_missing
                concept = str(r["semantic_type"]).lower()
                if uniqueness < 0.98 and "identifier" not in concept and not concept.endswith("_id"):
                    role = "feature"
                    r["training_role"] = "feature"
            # Unknown is not a reason to discard a potentially useful feature.
            # Keep it in the feature stream unless the profiler identifies a
            # specific exclusion role or the column is structurally empty/constant.
            if not r["is_target"] and role == "unknown" and non_missing > 0 and unique_count > 1:
                role = "feature"
                r["training_role"] = "feature"
            if r["is_target"]:
                keep = True
            else:
                keep = non_missing > 0 and unique_count > 1 and role not in self.EXCLUDED_ROLES
            rep = r["representation"]
            scale = r["measurement_scale"]
            if rep in {"numeric", "numeric_string", "formatted_numeric_string"} and scale in {"interval", "ratio"}:
                prep = "numerical"
                # semantic_type is a concept, never the measurement scale.
                if r["semantic_type"] in {"unknown", "categorical_attribute"}:
                    r["semantic_type"] = "quantitative_measure"
            elif scale == "ordinal":
                prep = "ordinal" if r["ordinal_mapping_status"] == "complete" else "ordinal_review_required"
            elif rep in {"datetime", "datetime_string"}:
                prep = "datetime"
            elif rep == "free_text":
                prep = "deferred_text"
            elif rep in {"categorical_string", "boolean"}:
                prep = "categorical"
            else:
                prep = "review_required"
            rows.append({
                "column": column,
                "semantic_type": r["semantic_type"],
                "measurement_scale": scale,
                "representation": rep,
                "training_role": role,
                "is_target": r["is_target"],
                "target_resolution": r["target_resolution"],
                "ordinal_categories": r["ordinal_categories"],
                "ordinal_mapping": r["ordinal_mapping"],
                "ordinal_mapping_status": r["ordinal_mapping_status"],
                "canonical_mapping": r["canonical_mapping"],
                "canonical_mapping_status": r["canonical_mapping_status"],
                "canonicalization_report": next((x for x in self.canonicalization_reports_ if x["column"] == column), None),
                "preprocessing_type": prep,
                "keep_for_training": bool(keep),
                "reasoning": r["reasoning"],
            })
        self.profile_ = pd.DataFrame(rows)
        self.header_profile_ = pd.DataFrame([
            {"column": col, **header_results[cid]} for cid, col in columns
        ])
        self.user_prompt_ = user_prompt
        self.target_column_ = target_column
        return self.profile_
