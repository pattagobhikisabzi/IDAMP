from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .canonicalizer import Canonicalizer
from .column_triage import NUMERIC_REPS, DATETIME_REPS, ColumnPlan, ColumnTriage
from .embedder import free_mlx_memory, mlx_memory_gb
from .entity_matcher import EntityMatcher
from .findings import finding, findings_frame, render_markdown
from .llm_reviewer import LLMReviewer, LLMUnavailable
from .normalizer import Normalizer
from .review_queue import ReviewQueue
from .utils import (apply_replacements, combine_frames, make_audit, match_key, parse_formatted_number,
                    to_object)

log = logging.getLogger("consistency.engine")
CANON_KINDS = {"categorical", "name_like", "code", "identifier", "ordinal"}
LEGACY_PROFILER_MODULE = "profiling.semantic_profiler_legacy"


def _cells_changed(before: pd.Series, after: pd.Series) -> int:
    try:
        a, b = to_object(before), to_object(after)
        same = (a == b) | (a.isna() & b.isna())
        return int((~same.fillna(False)).sum())
    except Exception:
        return 0


class ConsistencyEngine:
    """
    Orchestrates: profile hints -> column triage -> normalisation -> canonical rules ->
    entity resolution (embeddings) -> review queue (+ optional LLM reviewer) -> verified
    recombination -> report.

    Two ways to call it
      engine.run(df, target_column=...)                      stand-alone; returns a dict of results
      engine.transform(df, semantic_profile, ...)            drop-in for the SENSE pipeline; returns the
                                                             consistent DataFrame and fills `last_report_`

    Guarantees
      1. Target columns never go through normalisation, canonicalisation or entity resolution and are
         verified bit-for-bit.  (transform() additionally converts a numeric target stored as text,
         e.g. '$75,000', to a number - type only, values are never merged.)
      2. No column names or domain vocabularies are hard-coded; every decision is derived
         from the values in the column (ColumnTriage), a semantic profile is only a hint.
      3. Embeddings are computed only for distinct values of eligible columns, once, cached.
      4. Fuzzy merges that are not clearly safe go to a review queue instead of the data.
    """

    def __init__(
        self,
        normalizer: Normalizer | None = None,
        canonicalizer: Canonicalizer | None = None,
        entity_matcher: EntityMatcher | None = None,
        review_queue: ReviewQueue | None = None,
        triage: ColumnTriage | None = None,
        profiler: Any | None = None,          # any object with .profile(df) -> DataFrame
        auto_profile: bool = True,            # stand-alone runs: try the offline legacy profiler for hints
        column_overrides: dict[str, str] | None = None,   # {"col": "identifier" | "categorical" | ...}
        llm_reviewer: LLMReviewer | None = None,          # optional second opinion on queued merges
        keep_models_loaded: bool = False,                 # False: free each model as soon as its stage is done
    ):
        self.normalizer = normalizer or Normalizer()
        self.canonicalizer = canonicalizer or Canonicalizer()
        self.entity_matcher = entity_matcher or EntityMatcher()
        self.review_queue = review_queue or ReviewQueue()
        self.triage = triage or ColumnTriage()
        self.profiler = profiler
        self.auto_profile = auto_profile
        self.column_overrides = column_overrides or {}
        self.llm_reviewer = llm_reviewer
        self.keep_models_loaded = keep_models_loaded
        self.last_report_: dict[str, Any] = {}
        self.last_result_: dict[str, Any] = {}

    # ------------------------------------------------------------------ profiling
    def _profile(self, feature_df: pd.DataFrame, provided: pd.DataFrame | None) -> tuple[pd.DataFrame | None, str]:
        if provided is not None:
            return provided, "provided by caller"
        try:
            if self.profiler is not None:
                return self.profiler.profile(feature_df), "custom profiler object"
            if not self.auto_profile:
                return None, "disabled (using built-in column triage only)"
            import importlib

            mod = importlib.import_module(LEGACY_PROFILER_MODULE)
            return mod.SemanticProfiler().profile(feature_df), f"auto-run {LEGACY_PROFILER_MODULE} (offline, rule-based)"
        except ImportError as exc:
            return None, f"not available ({exc}); built-in column triage used"
        except Exception as exc:
            log.warning("Profiler failed: %s", exc)
            return None, f"profiler failed ({type(exc).__name__}: {exc}); built-in column triage used"

    @staticmethod
    def _valid_profile_mapping(series: pd.Series, mapping: dict) -> dict[str, str]:
        """Keep only mappings whose source AND target are values actually present (after normalisation)."""
        observed = {match_key(v): v for v in series.dropna().unique() if isinstance(v, str)}
        out = {}
        for src, dst in (mapping or {}).items():
            ks, kd = match_key(src), match_key(dst)
            if ks in observed and kd in observed and ks != kd:
                out[observed[ks]] = observed[kd]
        return out

    # ------------------------------------------------------------------ main
    def run(
        self,
        df: pd.DataFrame,
        target_column: str | list[str] | None = None,
        columns: list[str] | None = None,
        reference_values: Mapping[str, Sequence[str]] | None = None,
        profiler_metadata: pd.DataFrame | None = None,
        auto_resolve_policy: str | None = None,        # None | "conservative" | "threshold" | "aggressive"
        auto_resolve_min_confidence: float = 0.85,
        profile_mappings: Mapping[str, Mapping[str, str]] | None = None,   # validated aliases from a semantic profile
    ) -> dict[str, Any]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if df.columns.duplicated().any():
            raise ValueError(f"Duplicate column names: {df.columns[df.columns.duplicated()].tolist()}")

        original = df.copy(deep=True)
        orig_index = df.index
        work = df.copy(deep=True).reset_index(drop=True)       # duplicate/odd indexes cannot break alignment

        targets: list[str] = []
        if target_column:
            targets = [target_column] if isinstance(target_column, str) else list(target_column)
        missing = [t for t in targets if t not in work.columns]
        if missing:
            raise KeyError(f"Target column(s) {missing} not found in dataset.")

        # 1. target isolation: everything below only ever sees `feature_df`
        feature_df = work.drop(columns=targets)
        target_snapshot = work[targets].copy(deep=True)

        # 2. profile hints + triage (the real decision maker)
        meta, profiling_status = self._profile(feature_df, profiler_metadata)
        plans = self.triage.plan(feature_df, profiler_metadata=meta, columns=columns, overrides=self.column_overrides)
        kinds = {p.column: p.kind for p in plans}
        options = {p.column: {"threshold": p.coerce_threshold, "force": p.force_coerce} for p in plans if p.coerce}

        # 3. learned human decisions become rules before anything else runs
        self.canonicalizer.add_rules(self.review_queue.export_canonical_rules(human_only=True), persist=False)

        # 4. normalisation
        norm_cols = [p.column for p in plans if p.normalize]
        normalized, normalization_audit = self.normalizer.transform(
            feature_df, columns=norm_cols, column_kinds=kinds, column_options=options)

        # 5. canonical rules: aliases from a semantic profile first (validated), then user/learned rules
        canon_cols = [p.column for p in plans if p.kind in CANON_KINDS]
        canonicalized = normalized
        profile_audit_rows = []
        for col, mapping in (profile_mappings or {}).items():
            if col not in canonicalized.columns or col not in canon_cols:
                continue
            valid = self._valid_profile_mapping(canonicalized[col], dict(mapping or {}))
            if valid:
                tmp = Canonicalizer(mappings={col: valid})
                new, rows = tmp.canonicalize_series(canonicalized[col], col, method="semantic_profile_mapping")
                canonicalized = canonicalized.copy()
                canonicalized[col] = new
                profile_audit_rows += rows
        canonicalized, canonicalization_audit = self.canonicalizer.transform(canonicalized, columns=canon_cols)
        canonicalization_audit = combine_frames(make_audit(profile_audit_rows), canonicalization_audit)
        self._mark_applied_rules(canonicalization_audit)

        # 6. entity resolution (+ embeddings on distinct values of eligible columns only)
        ent_cols = [p.column for p in plans if p.resolve_entities]
        embed_cols = {p.column for p in plans if p.use_embeddings}
        log.info("Entity resolution on %d column(s); %d of them eligible for embeddings: %s",
                 len(ent_cols), len(embed_cols), sorted(embed_cols)[:8])
        print(f"[consistency] columns eligible for embeddings: {sorted(embed_cols)}", flush=True)
        ent = self.entity_matcher.transform(
            canonicalized, columns=ent_cols, column_kinds=kinds, embed_columns=embed_cols,
            reference_values=dict(reference_values or {}), suppressed_pairs=self.review_queue.rejected_pairs(),
        )
        processed = ent.df
        entity_audit = ent.audit
        emb_status_snapshot = self.entity_matcher.embedding_status()
        if not self.keep_models_loaded:
            self.entity_matcher.unload_embedder()      # Harrier is not needed after matching -> free it BEFORE the LLM loads

        # 7. review queue (+ optional LLM second opinion)
        llm_verdicts = pd.DataFrame()
        llm_findings: list[dict] = []
        self.review_queue.withdraw_stale(set(ent_cols), ent.reviews)   # drop obsolete pending items
        if not ent.reviews.empty:
            self.review_queue.add(ent.reviews)
        run_ids = self.review_queue.ids_for(ent.reviews) if not ent.reviews.empty else set()
        if self.llm_reviewer is not None and run_ids:
            try:
                llm_verdicts = self.llm_reviewer.review_queue(self.review_queue, processed, review_ids=run_ids)
                vc = llm_verdicts["verdict"].value_counts().to_dict() if not llm_verdicts.empty else {}
                llm_findings.append(finding("info", None, "llm_review",
                                            f"LLM reviewed {len(llm_verdicts)} queued merges: {vc}."))
            except LLMUnavailable as exc:
                llm_findings.append(finding("warning", None, "llm_unavailable",
                                            f"LLM reviewer could not run, items stay pending: {exc}"))
        if self.llm_reviewer is not None and not self.keep_models_loaded:
            self.llm_reviewer.unload()
        if auto_resolve_policy is not None:
            self.review_queue.auto_resolve(policy=auto_resolve_policy, min_confidence=auto_resolve_min_confidence,
                                           review_ids=run_ids)
        if auto_resolve_policy is not None or not llm_verdicts.empty:
            processed, applied = self.apply_approved_reviews(processed, review_ids=run_ids)
            entity_audit = combine_frames(entity_audit, applied)

        # 8. recombine + verify targets
        final = work.copy()
        for col in feature_df.columns:
            new = processed[col]
            before = feature_df[col]
            if isinstance(before.dtype, pd.CategoricalDtype) and new.dtype == object:
                new = new.astype("category")
            elif new.dtype == object and before.dtype != object and pd.api.types.is_string_dtype(before):
                try:
                    new = new.astype(before.dtype)
                except (TypeError, ValueError):
                    pass
            final[col] = new
        for t in targets:
            if not final[t].equals(target_snapshot[t]):
                raise RuntimeError(f"SAFETY VIOLATION: target column '{t}' was modified!")
        final = final[list(df.columns)]
        final.index = orig_index

        # 9. audits, plan, findings, summary
        target_audit = make_audit([{"stage": "target_guard", "column": t, "operation": "target_protection_guard",
                                    "original_value": "ALL_VALUES", "new_value": "UNTOUCHED", "occurrences": len(df),
                                    "confidence": 1.0, "method": "verified_equal", "detail": ""} for t in targets])
        full_audit = combine_frames(target_audit, normalization_audit, canonicalization_audit, entity_audit)

        plan_df = ColumnTriage.to_frame(plans)
        changed = {c: _cells_changed(feature_df[c], final[c].reset_index(drop=True)) for c in feature_df.columns}
        plan_df["cells_changed"] = plan_df["column"].map(changed).fillna(0).astype(int)

        all_findings = self._plan_findings(plans, normalization_audit) + ent.findings + llm_findings
        pending = self.review_queue.get_pending()
        emb = emb_status_snapshot
        if emb["available"]:
            emb_txt = (f"{emb.get('model')}: {emb.get('computed', 0)} new texts embedded, "
                       f"{emb.get('cache_hits', 0)} served from cache")
        elif not emb["enabled"]:
            emb_txt = "disabled"
        elif emb["available"] is None:
            emb_txt = "enabled but not needed (no column required embeddings)"
        else:
            emb_txt = f"UNAVAILABLE - lexical-only fallback ({emb['error']})"

        summary = {
            "n_rows": len(df), "n_columns": df.shape[1], "target_columns": targets,
            "profiling_status": profiling_status, "embedding_status": emb_txt,
            "columns_by_kind": plan_df["kind"].value_counts().to_dict(),
            "columns_changed": int((plan_df["cells_changed"] > 0).sum()),
            "cells_changed": int(plan_df["cells_changed"].sum()),
            "audit_rows": len(full_audit), "pending_reviews": len(pending),
            "auto_resolve_policy": auto_resolve_policy,
            "mlx_memory_after_run": mlx_memory_gb(),
            "llm_reviewed": len(llm_verdicts),
            "llm_verdicts": llm_verdicts["verdict"].value_counts().to_dict() if not llm_verdicts.empty else {},
        }
        result = {
            "original_data": original, "processed_data": final, "target_columns": targets,
            "normalization_audit": normalization_audit, "canonicalization_audit": canonicalization_audit,
            "entity_audit": entity_audit, "target_audit": target_audit, "audit": full_audit,
            "review_queue": pending, "column_plan": plan_df, "clusters": ent.clusters,
            "findings": findings_frame(all_findings), "column_stats": pd.DataFrame(ent.column_stats),
            "embedding_status": emb, "summary": summary, "llm_verdicts": llm_verdicts,
            "run_review_ids": run_ids,
        }
        result["report_md"] = render_markdown(result)
        self.last_result_ = result
        return result

    # ------------------------------------------------------------------ SENSE pipeline adapter
    def transform(
        self,
        df: pd.DataFrame,
        semantic_profile: pd.DataFrame,
        schema_profile: pd.DataFrame | None = None,
        statistical_profile: pd.DataFrame | None = None,
        semantic_profiler: Any | None = None,
    ) -> pd.DataFrame:
        """
        Drop-in replacement for the SENSE ConsistencyEngine.transform().

        Uses the semantic profile (representation / measurement scale / training role / is_target /
        validated canonical_mapping) as hints, runs the full pipeline of this package and returns a
        DataFrame with the SAME columns, order and row count as `df`.
        `last_report_` carries the keys SENSE expects (normalization, canonicalization,
        embedding_similarity, embedding_summary, ...) plus `run` (the complete result dict).
        `semantic_profiler` is accepted for API compatibility; this engine never calls its model -
        uncertain merges go to the local MLX LLMReviewer (if configured) or to the review queue.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if not isinstance(semantic_profile, pd.DataFrame) or "column" not in semantic_profile.columns:
            raise TypeError("semantic_profile must contain a 'column' column")
        original_columns = list(df.columns)

        sp = semantic_profile.copy()
        is_target = sp["is_target"].astype(bool) if "is_target" in sp.columns else pd.Series(False, index=sp.index)
        targets = [c for c in sp.loc[is_target, "column"].tolist() if c in df.columns]
        profile_mappings: dict[str, dict] = {}
        if "canonical_mapping" in sp.columns:
            for _, r in sp.iterrows():
                m = r.get("canonical_mapping")
                if isinstance(m, dict) and m and r["column"] in df.columns and r["column"] not in targets:
                    profile_mappings[r["column"]] = m
        # structured values reported by the statistical profile are never touched (triage also checks the data)
        res = self.run(df, target_column=targets or None, profiler_metadata=sp, profile_mappings=profile_mappings)
        out = res["processed_data"].copy()

        # type-only coercion of the target (e.g. '$75,000' -> 75000.0); values are never merged or renamed
        target_rows = []
        rep_of = dict(zip(sp["column"], sp["representation"])) if "representation" in sp.columns else {}
        for t in targets:
            rep = str(rep_of.get(t, "")).lower()
            s = out[t]
            if s.dtype == object or pd.api.types.is_string_dtype(s):
                counts = s.dropna().value_counts()
                if rep in NUMERIC_REPS and not counts.empty:
                    parsed = {u: parse_formatted_number(u) for u in counts.index}
                    ok = sum(int(c) for u, c in counts.items() if not np.isnan(parsed[u]))
                    if ok / int(counts.sum()) >= self.triage.cfg.profile_parse_threshold:
                        out[t] = s.map(parsed).astype("float64")
                        target_rows.append({"column": t, "action": "target_numeric_parsing", "changed_values": int(counts.sum())})
                elif rep in DATETIME_REPS and not counts.empty:
                    try:
                        parsed_dt = pd.to_datetime(s, errors="coerce", format="mixed")
                    except (TypeError, ValueError):
                        parsed_dt = pd.to_datetime(s, errors="coerce")
                    if parsed_dt.notna().sum() / max(1, int(s.notna().sum())) >= self.triage.cfg.profile_parse_threshold:
                        out[t] = parsed_dt
                        target_rows.append({"column": t, "action": "target_datetime_parsing", "changed_values": int(s.notna().sum())})
        if list(out.columns) != original_columns or len(out) != len(df):
            raise RuntimeError("Consistency Engine invariant failed: original columns/order/rows were not preserved")

        self.last_report_ = self._sense_report(res, target_rows, schema_profile, statistical_profile, semantic_profiler)
        return out

    def _sense_report(self, res, target_rows, schema_profile, statistical_profile, semantic_profiler) -> dict:
        norm = getattr(self.normalizer, "report_", pd.DataFrame())
        norm = pd.concat([norm, pd.DataFrame(target_rows)], ignore_index=True) if target_rows else norm
        canon_all = combine_frames(res["canonicalization_audit"], res["entity_audit"])
        canon_report = Canonicalizer._summarise(canon_all)

        # candidate-pair table: automatic merges + every queued pair with its verdict
        pairs = []
        ea = res["entity_audit"]
        if ea is not None and not ea.empty:
            for _, r in ea[ea["operation"] == "entity_merge"].iterrows():
                pairs.append({"column": r["column"], "source": r["original_value"], "canonical": r["new_value"],
                              "similarity": r["confidence"], "method": r["method"],
                              "reviewed_by_llm": False, "decision": "auto_mapping"})
        q = self.review_queue.get_all()
        ids = res.get("run_review_ids") or set()
        if not q.empty and ids:
            for _, r in q[q["review_id"].isin(ids)].iterrows():
                status = str(r.get("status"))
                by_llm = str(r.get("reviewer", "")).startswith("auto_llm")
                decision = {"approved": "llm_mapping" if by_llm else "review_mapping",
                            "applied": "llm_mapping" if by_llm else "review_mapping",
                            "rejected": "llm_declined" if by_llm else "declined",
                            "pending_review": "pending_review"}.get(status, status)
                pairs.append({"column": r["column"], "source": r["original_value"], "canonical": r["candidate_value"],
                              "similarity": r.get("confidence"), "method": r.get("method"),
                              "reviewed_by_llm": by_llm, "decision": decision})
        sim_cols = ["column", "source", "canonical", "similarity", "method", "reviewed_by_llm", "decision"]
        similarity = pd.DataFrame(pairs, columns=sim_cols)

        stats = res["column_stats"]
        summary_rows = []
        if stats is not None and not stats.empty:
            for _, s in stats.iterrows():
                col = s["column"]
                sub = similarity[similarity["column"] == col]
                n_llm = int((sub["decision"] == "llm_mapping").sum())
                if not s.get("fuzzy_matching", True):
                    status = "closed_vocabulary_case_spacing_only"
                elif s.get("used_embeddings", False):
                    status = "embeddings_and_lexical"
                else:
                    status = "lexical_only"
                summary_rows.append({
                    "column": col, "unique_values": s.get("n_unique_before"),
                    "candidate_pairs": int(len(sub[sub["decision"] != "auto_mapping"])),
                    "auto_mappings": int((sub["decision"] == "auto_mapping").sum()),
                    "llm_mappings": n_llm, "status": status})
        return {
            "normalization": norm.copy(),
            "canonicalization": canon_report,
            "embedding_similarity": similarity,
            "embedding_summary": pd.DataFrame(summary_rows, columns=["column", "unique_values", "candidate_pairs",
                                                                     "auto_mappings", "llm_mappings", "status"]),
            "schema_profile_used": schema_profile is not None,
            "statistical_profile_used": statistical_profile is not None,
            "semantic_profile_used": True,
            "qwen_model_calls": int(getattr(semantic_profiler, "model_calls_", 0)) if semantic_profiler is not None else 0,
            "llm_model_calls": int(getattr(self.llm_reviewer, "stats", {}).get("model_calls", 0)) if self.llm_reviewer else 0,
            "review_queue": res["review_queue"], "findings": res["findings"], "audit": res["audit"],
            "column_plan": res["column_plan"], "summary": res["summary"], "run": res,
        }

    # ------------------------------------------------------------------ findings from the plan
    @staticmethod
    def _plan_findings(plans: list[ColumnPlan], norm_audit: pd.DataFrame) -> list[dict]:
        out: list[dict] = []
        for p in plans:
            s = p.stats
            if p.kind in {"constant", "empty"}:
                out.append(finding("warning", p.column, f"{p.kind}_column", f"{p.reason}; carries no information as a feature."))
            elif p.kind == "numeric_string_noisy":
                out.append(finding("warning", p.column, "numeric_with_junk_tokens",
                                   f"{p.reason}. Fix or null the junk tokens to let this become numeric.",
                                   examples=s.get("non_numeric_examples")))
            elif p.kind == "datetime_string":
                out.append(finding("info", p.column, "dates_stored_as_text",
                                   "Dates stored as text (parsed when the profile asks for it or Normalizer(normalize_dates=True))."))
            elif p.kind in {"identifier", "code"}:
                out.append(finding("info", p.column, f"{p.kind}_left_alone", p.reason))
            elif p.kind == "ordinal":
                out.append(finding("info", p.column, "ordinal_left_alone", "ordered categories are never fuzzy-merged"))
            elif p.kind == "free_text":
                out.append(finding("info", p.column, "free_text_left_alone", p.reason))
            elif p.kind == "unsupported":
                out.append(finding("warning", p.column, "unsupported_values", p.reason))
        if norm_audit is not None and not norm_audit.empty:
            miss = norm_audit[norm_audit["operation"] == "missing_token_to_null"].groupby("column")["occurrences"].sum()
            for col, n in miss.items():
                out.append(finding("info", col, "missing_tokens_nulled", f"{int(n)} placeholder tokens (e.g. 'N/A', '-') converted to real nulls."))
            for _, r in norm_audit[norm_audit["operation"] == "dtype_coercion"].iterrows():
                out.append(finding("info", r["column"], "dtype_coerced", f"{r['original_value']} -> {r['new_value']} {r['detail']}".strip()))
            for _, r in norm_audit[norm_audit["operation"] == "dtype_coercion_rejected"].iterrows():
                out.append(finding("warning", r["column"], "dtype_coercion_rejected", str(r["detail"])))
        return out

    # ------------------------------------------------------------------ review handling
    def _mark_applied_rules(self, canon_audit: pd.DataFrame) -> None:
        if canon_audit is None or canon_audit.empty:
            return
        hit = {(r["column"], match_key(r["original_value"])) for _, r in canon_audit.iterrows()}
        for rec in self.review_queue.records:
            if rec["status"] == "approved" and (rec["column"], match_key(rec["original_value"])) in hit:
                self.review_queue.mark_applied(rec["review_id"])

    def apply_approved_reviews(self, df: pd.DataFrame, review_ids: set[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply approved queue items to `df` (chains like US->USA->United States are followed);
        human approvals are also learned as permanent rules."""
        result = df.copy(deep=True)
        rows, human_rules = [], {}
        per_col: dict[str, dict[str, dict]] = {}
        for rec in list(self.review_queue.records):
            if rec["status"] != "approved" or (review_ids is not None and rec["review_id"] not in review_ids):
                continue
            col = rec.get("column")
            if col in result.columns:
                per_col.setdefault(col, {})[rec["original_value"]] = rec
        for col, recs in per_col.items():
            def final(v: str) -> str:
                seen = {v}
                while v in recs and recs[v].get("approved_value") not in seen:
                    v = recs[v]["approved_value"]
                    seen.add(v)
                return v
            work = to_object(result[col])
            counts = work.value_counts()
            repl = {}
            for orig, rec in recs.items():
                target = final(orig)
                if target != orig and orig in counts.index:
                    repl[orig] = target
                    rows.append({"stage": "entity_resolution", "column": col, "operation": "approved_review_applied",
                                 "original_value": orig, "new_value": target, "occurrences": int(counts[orig]),
                                 "confidence": rec.get("confidence"), "method": f"review:{rec.get('reviewer')}",
                                 "detail": f"review_id={rec['review_id']}"})
            result[col] = apply_replacements(work, repl)
            for orig, rec in recs.items():
                self.review_queue.mark_applied(rec["review_id"])
                if not str(rec.get("reviewer", "")).startswith("auto_"):
                    human_rules.setdefault(col, {})[orig] = rec["approved_value"]
        if human_rules:
            self.canonicalizer.add_rules(human_rules)
        return result, make_audit(rows)

    def promote_approved_reviews_to_canonicalizer(self) -> int:
        """Persist every human-approved decision as a permanent canonical rule."""
        return self.canonicalizer.add_rules(self.review_queue.export_canonical_rules(human_only=True))

    # ------------------------------------------------------------------ outputs
    def save_outputs(self, result: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
        """Write every artefact to a folder and return {name: path}."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}

        def _csv(name: str, df: pd.DataFrame, index: bool = False) -> None:
            if df is not None and not df.empty:
                p = out / f"{name}.csv"
                df.to_csv(p, index=index)
                paths[name] = p

        try:
            p = out / "processed_data.parquet"
            result["processed_data"].to_parquet(p)
            paths["processed_data"] = p
        except Exception:
            _csv("processed_data", result["processed_data"])
        _csv("audit", result["audit"])
        _csv("column_plan", result["column_plan"])
        _csv("clusters", result["clusters"])
        _csv("findings", result["findings"].assign(evidence=result["findings"]["evidence"].map(
            lambda e: json.dumps(e, default=str, ensure_ascii=False) if e else "")))
        _csv("column_stats", result["column_stats"])
        _csv("llm_verdicts", result.get("llm_verdicts"))
        sheet = self.review_queue.export_review_sheet(out / "review_sheet.csv")
        if not result["review_queue"].empty:
            paths["review_sheet"] = sheet
        else:
            sheet.unlink(missing_ok=True)
        (out / "report.md").write_text(result["report_md"], encoding="utf-8")
        paths["report"] = out / "report.md"
        (out / "summary.json").write_text(json.dumps(result["summary"], indent=2, default=str), encoding="utf-8")
        paths["summary"] = out / "summary.json"
        return paths