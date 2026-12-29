from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .utils import has_complex_values, match_key, parse_formatted_number, parse_numeric

DEFAULT_MISSING_MARKERS = {
    "", "-", "--", "---", "—", "–", "?", "n/a", "#n/a", "na", "n.a.", "null", "none",
    "nan", "nil", "missing", "not available", "na/", "n/a/",
}
BOOL_TRUE = {"true", "t", "yes", "y", "1", "1.0"}
BOOL_FALSE = {"false", "f", "no", "n", "0", "0.0"}
_DATE_RE = re.compile(
    r"(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})|(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b)", re.I
)

TEXT_KINDS = {"categorical", "name_like", "code", "identifier", "free_text", "numeric_string_noisy",
              "ordinal", "measurement_text"}
NUMERIC_REPS = {"numeric", "numeric_string", "formatted_numeric_string"}
DATETIME_REPS = {"datetime", "datetime_string"}
EXCLUDED_TRAINING_ROLES = {"identifier", "administrative", "target_leakage"}


@dataclass
class TriageConfig:
    missing_markers: set[str] = field(default_factory=lambda: set(DEFAULT_MISSING_MARKERS))
    cat_max_unique: int = 100          # <= this many distinct values -> categorical
    cat_max_ratio: float = 0.05        # or distinct/rows <= this
    name_like_max_ratio: float = 0.5   # between categorical and identifier
    identifier_ratio: float = 0.9      # distinct/rows above this -> identifier (n >= min_rows_for_ratio)
    min_rows_for_ratio: int = 50
    free_text_tokens: float = 6.0
    free_text_chars: float = 60.0
    code_digit_ratio: float = 0.25
    max_embed_cardinality: int = 3000
    min_embed_key_len: float = 3.0
    profile_parse_threshold: float = 0.80   # share of values that must parse when a PROFILE says numeric/date


@dataclass
class ColumnPlan:
    column: str
    kind: str
    normalize: bool = False
    coerce: str | None = None          # "boolean" | "numeric" | "datetime"
    coerce_threshold: float = 1.0      # share of values that must parse before the dtype is changed
    force_coerce: bool = False         # True when a semantic profile (not just our own look) asked for it
    resolve_entities: bool = False
    use_embeddings: bool = False
    reason: str = ""
    decided_by: str = "value_analysis"     # "semantic_profile" | "value_analysis"
    profiler_role: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict:
        d = asdict(self)
        stats = d.pop("stats")
        d.update(stats)
        return d


class ColumnTriage:
    """
    Looks at the real values of every column and decides:
      * which columns are left strictly alone (numeric, dates, IDs, codes, free text, nested values)
      * which get text normalisation / dtype coercion
      * which get entity resolution, and of those, which are worth embedding.

    PROFILE FIRST.  When a SENSE semantic profile is supplied (columns `representation`,
    `measurement_scale`, `training_role`, ...), that profile - together with the schema and
    statistical profiles - IS the decision: nothing it already answered is measured again
    (no number/date parsing, no text-length analysis, no identifier detection).  Only facts
    the profiles cannot give are read from the data: whether the distinct values are worth
    embedding.  Parsing safety checks stay in the Normalizer (it refuses a conversion if too
    few values parse).

    Without a usable profile (none given, the legacy rule-based profile, or representation
    'unknown'/'mixed') the values alone decide, as before.
    """

    def __init__(self, config: TriageConfig | None = None):
        self.cfg = config or TriageConfig()

    # ------------------------------------------------------------------
    def plan(
        self,
        df: pd.DataFrame,
        profiler_metadata: pd.DataFrame | None = None,
        columns: Iterable[str] | None = None,
        overrides: dict[str, str] | None = None,
        schema_profile: pd.DataFrame | None = None,
        statistical_profile: pd.DataFrame | None = None,
    ) -> list[ColumnPlan]:
        info = self._profile_info(profiler_metadata)
        schema_rows = self._rows_by_column(schema_profile)
        stats_rows = self._rows_by_column(statistical_profile)
        selected = set(columns) if columns is not None else None
        overrides = overrides or {}
        plans: list[ColumnPlan] = []
        for col in df.columns:
            if selected is not None and col not in selected:
                plans.append(ColumnPlan(col, "excluded_by_user", reason="not in `columns`"))
                continue
            plan = self._plan_column(df[col], col, info.get(str(col), {}),
                                     schema_rows.get(str(col)), stats_rows.get(str(col)))
            if col in overrides:
                plan = self._apply_kind(plan, overrides[col], f"user override -> {overrides[col]}")
            plans.append(plan)
        return plans

    @staticmethod
    def to_frame(plans: list[ColumnPlan]) -> pd.DataFrame:
        return pd.DataFrame([p.to_row() for p in plans])

    # ------------------------------------------------------------------
    @staticmethod
    def _rows_by_column(frame: pd.DataFrame | None) -> dict[str, dict]:
        if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty or "column" not in frame:
            return {}
        return {str(r["column"]): r for r in frame.to_dict("records")}

    @staticmethod
    def _profile_driven(info: dict) -> bool:
        """A SENSE profile with a usable representation decides the column by itself."""
        return info.get("representation") not in (None, "unknown", "mixed")

    @staticmethod
    def _profile_info(meta: pd.DataFrame | None) -> dict[str, dict]:
        """{column: {role, representation, scale, training_role, semantic_type}} from either profile format."""
        if meta is None or not isinstance(meta, pd.DataFrame) or meta.empty or "column" not in meta:
            return {}
        out: dict[str, dict] = {}
        for _, r in meta.iterrows():
            def g(name):
                v = r.get(name) if name in meta.columns else None
                return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip().lower()
            out[str(r["column"])] = {
                "role": g("semantic_role"),
                "representation": g("representation"),
                "scale": g("measurement_scale"),
                "training_role": g("training_role"),
                "semantic_type": g("semantic_type"),
            }
        return out

    @staticmethod
    def _hint_kind(info: dict) -> str | None:
        """Map profile fields to a triage kind (None = no opinion)."""
        role = info.get("role")
        if role:
            if role == "identifier" or re.search(r"(^|[_\W])(id|identifier|key|uuid)($|[_\W])", role):
                return "identifier"
            if role == "ordered_category":
                return "ordinal"
            if role in {"measurement", "numeric_measurement", "percentage", "datetime"}:
                return "measurement_text"
            if role == "complex_data":
                return "unsupported"
            if any(t in role for t in ("free_text", "long_text", "narrative", "description", "comment")):
                return "free_text"
        tr, rep, scale = info.get("training_role"), info.get("representation"), info.get("scale")
        if tr in EXCLUDED_TRAINING_ROLES:
            return "identifier"
        if tr == "auxiliary_text" or rep == "free_text":
            return "free_text"
        if scale == "ordinal":
            return "ordinal"
        return None

    # ------------------------------------------------------------------
    def _apply_kind(self, plan: ColumnPlan, kind: str, reason: str) -> ColumnPlan:
        plan.kind = kind
        plan.reason = reason
        plan.normalize = kind in TEXT_KINDS or kind in {"boolean_string", "numeric_string", "datetime_string"}
        plan.coerce = {"boolean_string": "boolean", "numeric_string": "numeric", "datetime_string": "datetime"}.get(kind)
        plan.resolve_entities = kind in {"categorical", "name_like"}
        if not plan.resolve_entities:
            plan.use_embeddings = False
        return plan

    def _plan_from_profile(self, s: pd.Series, plan: ColumnPlan, info: dict,
                           schema_row: dict | None, stats_row: dict | None) -> ColumnPlan:
        """Decide a column from the SENSE profiles only (no re-analysis of the values)."""
        cfg = self.cfg
        rep, scale, tr = info.get("representation"), info.get("scale"), info.get("training_role")
        plan.decided_by = "semantic_profile"
        label = f"semantic profile (representation={rep}, scale={scale}, role={tr})"

        # counts: from the schema profile when given, otherwise one cheap pandas call
        n_total = len(s)
        if schema_row is not None and schema_row.get("missing_count") is not None:
            n = max(0, n_total - int(schema_row["missing_count"]))
        else:
            n = int(s.notna().sum())
        if schema_row is not None and schema_row.get("unique_count") is not None:
            u = int(schema_row["unique_count"])
        else:
            try:
                u = int(s.nunique(dropna=True))
            except TypeError:
                u = int(s.dropna().map(repr).nunique())
        plan.stats.update({"n_nonnull": n, "n_unique": u, "unique_ratio": round(u / n, 4) if n else 0.0})

        kind_in_stats = str((stats_row or {}).get("data_kind", "")).lower()
        if kind_in_stats == "complex" or (stats_row is None and has_complex_values(s)):
            return self._apply_kind(plan, "unsupported", "nested values (lists/dicts/arrays) - left untouched")
        if n == 0:
            return self._apply_kind(plan, "empty", "all values missing (schema profile)")
        if u <= 1:
            return self._apply_kind(plan, "constant", "single distinct value (schema profile)")

        # the stored type comes first (a date column is parsed even if its role is 'administrative');
        # the training role only decides whether the column may be merged / embedded afterwards
        if rep in NUMERIC_REPS:
            plan = self._apply_kind(plan, "numeric_string", f"{label}: numbers stored as text")
            plan.coerce_threshold, plan.force_coerce = cfg.profile_parse_threshold, True
            return plan
        if rep in DATETIME_REPS:
            plan = self._apply_kind(plan, "datetime_string", f"{label}: dates stored as text")
            plan.coerce_threshold, plan.force_coerce = cfg.profile_parse_threshold, True
            return plan
        if tr in EXCLUDED_TRAINING_ROLES:
            return self._apply_kind(plan, "identifier", f"{label}: excluded role - cleanup only, never merged")
        if tr == "auxiliary_text" or rep == "free_text":
            return self._apply_kind(plan, "free_text", f"{label}: whitespace/unicode cleanup only")
        if scale == "ordinal":
            return self._apply_kind(plan, "ordinal", f"{label}: ordered levels are never fuzzy-merged")

        # nominal categorical / boolean: cardinality (already in the schema profile) picks the treatment
        ratio = u / n
        if rep == "boolean":
            kind, why = "categorical", f"{label}: two-state values"
        elif n >= cfg.min_rows_for_ratio and ratio > cfg.identifier_ratio:
            kind, why = "identifier", f"{label}: {ratio:.0%} of rows are distinct"
        elif u <= cfg.cat_max_unique or ratio <= cfg.cat_max_ratio or (n < cfg.min_rows_for_ratio and u <= max(20, n // 2)):
            kind, why = "categorical", f"{label}: {u} distinct values"
        elif ratio <= cfg.name_like_max_ratio:
            kind, why = "name_like", f"{label}: {u} distinct values, lexical-first"
        else:
            kind, why = "identifier", f"{label}: high-cardinality text"
        plan = self._apply_kind(plan, kind, why)

        # the one thing the profiles cannot tell us: are the DISTINCT values worth embedding?
        if plan.resolve_entities:
            if rep == "boolean":
                plan.use_embeddings = False
            elif u > cfg.max_embed_cardinality:
                plan.use_embeddings = False
                plan.reason += f"; embeddings skipped ({u} distinct values > {cfg.max_embed_cardinality})"
            else:
                keys = {match_key(v) for v in s.dropna().unique() if isinstance(v, str)}
                plan.stats["n_unique_keys"] = len(keys)
                avg_key_len = float(np.mean([len(k) for k in keys])) if keys else 0.0
                if len(keys) < 2:
                    plan.use_embeddings = False
                elif avg_key_len < cfg.min_embed_key_len:
                    plan.use_embeddings = False
                    plan.reason += "; embeddings skipped (values too short to embed reliably)"
                else:
                    plan.use_embeddings = True
        return plan

    def _plan_column(self, s: pd.Series, col: str, info: dict,
                     schema_row: dict | None = None, stats_row: dict | None = None) -> ColumnPlan:
        cfg = self.cfg
        plan = ColumnPlan(col, "unknown", profiler_role=info.get("role") or info.get("semantic_type"))
        n_total = len(s)
        plan.stats = {"n_rows": n_total, "null_rate": round(float(s.isna().mean()), 4) if n_total else 0.0}
        rep = info.get("representation")

        if pd.api.types.is_bool_dtype(s):
            return self._apply_kind(plan, "boolean", "native boolean dtype")
        if pd.api.types.is_numeric_dtype(s):
            return self._apply_kind(plan, "numeric", "native numeric dtype - untouched")
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
            return self._apply_kind(plan, "datetime", "native datetime dtype - untouched")

        if self._profile_driven(info):
            return self._plan_from_profile(s, plan, info, schema_row, stats_row)

        vals = s.dropna()
        if vals.empty:
            return self._apply_kind(plan, "empty", "all values missing")
        if has_complex_values(vals):
            return self._apply_kind(plan, "unsupported", "nested values (lists/dicts/arrays) - left untouched")
        try:
            str_vals = vals.astype(str).str.strip()
        except Exception as exc:  # exotic objects
            return self._apply_kind(plan, "unsupported", f"cannot stringify values: {exc}")
        str_vals = str_vals[~str_vals.str.casefold().isin(cfg.missing_markers)]
        if str_vals.empty:
            return self._apply_kind(plan, "empty", "only missing-value tokens")

        counts = str_vals.value_counts()
        n, u = int(counts.sum()), len(counts)
        idx = pd.Series(counts.index.astype(str), dtype=object)
        w = counts.to_numpy()
        plan.stats.update({"n_nonnull": n, "n_unique": u, "unique_ratio": round(u / n, 4),
                           "top_values": " | ".join(idx.head(4).tolist())})
        if u == 1:
            return self._apply_kind(plan, "constant", "single distinct value")

        # ---- the semantic profile says this text column holds numbers / dates: honour it (with a parse check)
        if rep in NUMERIC_REPS:
            rate = float(w[idx.map(lambda v: not np.isnan(parse_formatted_number(v))).to_numpy()].sum() / n)
            plan.stats["profile_parse_rate"] = round(rate, 4)
            plan = self._apply_kind(plan, "numeric_string",
                                    f"semantic profile: representation '{rep}' ({rate:.0%} of values parse)")
            plan.coerce_threshold, plan.force_coerce = cfg.profile_parse_threshold, True
            return plan
        if rep in DATETIME_REPS:
            plan = self._apply_kind(plan, "datetime_string", f"semantic profile: representation '{rep}'")
            plan.coerce_threshold, plan.force_coerce = cfg.profile_parse_threshold, True
            return plan

        lower = set(idx.str.casefold())
        if u <= 12 and lower <= (BOOL_TRUE | BOOL_FALSE) and any(t.isalpha() for t in lower):
            return self._apply_kind(plan, "boolean_string", "values are yes/no/true/false style tokens")

        parsed = parse_numeric(idx)
        num_rate = float(w[parsed.notna().to_numpy()].sum() / n)
        if num_rate == 1.0:
            return self._apply_kind(plan, "numeric_string", "all values parse as numbers stored as text")
        if num_rate >= 0.95:
            bad = idx[parsed.isna()].head(5).tolist()
            plan.stats["non_numeric_examples"] = " | ".join(bad)
            return self._apply_kind(plan, "numeric_string_noisy", f"{num_rate:.1%} numeric but has junk tokens - not coerced")

        date_like = idx.str.contains(_DATE_RE)
        if float(w[date_like.to_numpy()].sum() / n) >= 0.8:
            sample = idx[date_like].head(500)
            try:
                dt = pd.to_datetime(sample, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                dt = pd.to_datetime(sample, errors="coerce")
            if dt.notna().mean() >= 0.95:
                return self._apply_kind(plan, "datetime_string", "values parse as dates stored as text")

        avg_len = float((idx.str.len().to_numpy() * w).sum() / n)
        avg_tok = float((idx.str.split().str.len().to_numpy() * w).sum() / n)
        digit_ratio = float((idx.str.count(r"\d").to_numpy() / idx.str.len().clip(lower=1).to_numpy() * w).sum() / n)
        ratio = u / n
        plan.stats.update({"avg_len": round(avg_len, 1), "avg_tokens": round(avg_tok, 2), "digit_ratio": round(digit_ratio, 3)})

        hinted = self._hint_kind(info)
        if avg_tok > cfg.free_text_tokens or avg_len > cfg.free_text_chars:
            kind, why = "free_text", "long multi-word text - whitespace/unicode cleanup only"
        elif digit_ratio >= cfg.code_digit_ratio and avg_tok <= 2:
            kind, why = "code", "digit-heavy single tokens (codes/zip/ids) - never fuzzy-merged"
        elif n >= cfg.min_rows_for_ratio and ratio > cfg.identifier_ratio:
            kind, why = "identifier", f"{ratio:.0%} of rows are distinct - identifier-like"
        elif u <= cfg.cat_max_unique or ratio <= cfg.cat_max_ratio or (n < cfg.min_rows_for_ratio and u <= max(20, n // 2)):
            kind, why = "categorical", f"{u} distinct values - entity resolution eligible"
        elif ratio <= cfg.name_like_max_ratio:
            kind, why = "name_like", f"{u} distinct short strings - lexical-first entity resolution"
        else:
            kind, why = "identifier", "high-cardinality short text - treated as identifier"

        if hinted == "unsupported":
            return self._apply_kind(plan, "unsupported", "profile: nested values")
        if hinted and kind in {"categorical", "name_like"}:
            kind, why = hinted, f"profile says {hinted}" + (f" (role '{info.get('role') or info.get('training_role') or info.get('scale')}')")

        plan = self._apply_kind(plan, kind, why)
        if plan.resolve_entities:
            n_keys = len({match_key(v) for v in idx})
            plan.stats["n_unique_keys"] = n_keys
            avg_key_len = float(np.mean([len(match_key(v)) for v in idx]))
            if n_keys < 2:
                plan.use_embeddings = False
            elif n_keys > cfg.max_embed_cardinality:
                plan.use_embeddings = False
                plan.reason += f"; embeddings skipped ({n_keys} > {cfg.max_embed_cardinality} distinct values)"
            elif avg_key_len < cfg.min_embed_key_len:
                plan.use_embeddings = False
                plan.reason += "; embeddings skipped (values too short to embed reliably)"
            else:
                plan.use_embeddings = True
        return plan
