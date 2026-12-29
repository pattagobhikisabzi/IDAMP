from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import apply_replacements, make_audit, match_key, to_object

GLOBAL = "*"   # rules stored under this column name apply to every column


class Canonicalizer:
    """
    Rule engine: explicit user mappings + rules learned from human review approvals.
    Domain-agnostic - contains no vocabulary.  Keys are compared with `match_key`
    (case / accents / punctuation / spacing insensitive), so one rule covers all spellings.
    Rule chains are followed (US -> USA, USA -> United States  =>  US -> United States).
    """

    def __init__(
        self,
        mappings: dict[str, dict[str, str]] | None = None,
        rule_store_path: str | Path | None = None,
        preserve_unmapped: bool = True,
    ):
        self.mappings: dict[str, dict[str, str]] = {}
        self.preserve_unmapped = preserve_unmapped
        self.rule_store_path = Path(rule_store_path) if rule_store_path else None
        self.report_ = pd.DataFrame()
        if self.rule_store_path and self.rule_store_path.exists():
            self.load_rules(self.rule_store_path)
        for col, col_map in (mappings or {}).items():
            self.add_mappings_for_column(col, col_map)

    @staticmethod
    def _normalize_key(key: Any) -> str:
        return match_key(key)

    def add_mappings_for_column(self, column: str, mapping: dict[str, str]) -> None:
        if not isinstance(mapping, dict):
            raise TypeError(f"Mapping for {column!r} must be a dictionary.")
        bucket = self.mappings.setdefault(column, {})
        for k, v in mapping.items():
            bucket[self._normalize_key(k)] = str(v)

    def add_rules(self, rules: dict[str, dict[str, str]], persist: bool = True) -> int:
        """Batch-register learned rules {column: {variant: canonical}}; saves once."""
        n = 0
        for col, col_rules in rules.items():
            self.add_mappings_for_column(col, col_rules)
            n += len(col_rules)
        if persist and n and self.rule_store_path:
            self.save_rules(self.rule_store_path)
        return n

    def add_rule(self, column: str, variant: str, canonical: str, persist: bool = True) -> None:
        self.add_rules({column: {variant: canonical}}, persist=persist)

    def save_rules(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.mappings, f, indent=2, ensure_ascii=False)

    def load_rules(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for col, rules in data.items():
                if isinstance(rules, dict):
                    self.add_mappings_for_column(col, rules)

    # ------------------------------------------------------------------
    def _rules_for(self, column: str) -> dict[str, str]:
        merged = dict(self.mappings.get(GLOBAL, {}))
        merged.update(self.mappings.get(column, {}))
        return merged

    def canonicalize_series(self, series: pd.Series, column: str, method: str = "user_or_learned_rule") -> tuple[pd.Series, list[dict]]:
        rules = self._rules_for(column)
        if not rules or series.empty:
            return series.copy(), []
        work = to_object(series)
        counts = work.value_counts(dropna=True)
        repl, rows = {}, []
        for orig, cnt in counts.items():
            if not isinstance(orig, str):
                continue
            canon = rules.get(self._normalize_key(orig))
            hops = 0
            while canon is not None and hops < 10:                       # follow chains to the final value
                nxt = rules.get(self._normalize_key(canon))
                if nxt is None or self._normalize_key(nxt) == self._normalize_key(canon):
                    break
                canon, hops = nxt, hops + 1
            if canon is not None and canon != orig:
                repl[orig] = canon
                rows.append({"stage": "canonicalization", "column": column, "operation": "canonical_rule",
                             "original_value": orig, "new_value": canon, "occurrences": int(cnt),
                             "confidence": 1.0, "method": method, "detail": ""})
        return apply_replacements(work, repl), rows

    def transform(self, df: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        result = df.copy(deep=True)
        audit: list[dict] = []
        for col in (columns if columns is not None else list(df.columns)):
            if col not in df.columns:
                continue
            if col not in self.mappings and GLOBAL not in self.mappings:
                continue
            if not (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])
                    or isinstance(df[col].dtype, pd.CategoricalDtype)):
                continue
            new, rows = self.canonicalize_series(df[col], col)
            result[col] = new
            audit += rows
        audit_df = make_audit(audit)
        self.report_ = self._summarise(audit_df)
        return result, audit_df

    @staticmethod
    def _summarise(audit: pd.DataFrame) -> pd.DataFrame:
        """SENSE-style report: column, mapping_count, replaced_values."""
        if audit is None or audit.empty:
            return pd.DataFrame(columns=["column", "mapping_count", "replaced_values"])
        g = audit.groupby("column").agg(mapping_count=("original_value", "nunique"), replaced_values=("occurrences", "sum"))
        return g.reset_index()[["column", "mapping_count", "replaced_values"]]