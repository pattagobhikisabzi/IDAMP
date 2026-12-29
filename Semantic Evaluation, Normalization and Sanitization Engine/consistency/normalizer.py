from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from .column_triage import BOOL_FALSE, BOOL_TRUE, DEFAULT_MISSING_MARKERS
from .utils import apply_replacements, make_audit, parse_formatted_number, to_object

NATIVE_KINDS = {"numeric", "datetime", "boolean", "empty", "constant", "unsupported", "excluded_by_user"}


class Normalizer:
    """
    Vectorised text/dtype normalisation.  All heavy work happens on the UNIQUE values of a
    column and is mapped back with one vectorised call, so cost scales with distinct
    values, not rows.  The behaviour per column is chosen by ColumnTriage (`column_kinds`).

    Numbers stored as text are parsed with a formatted-number parser: '$75,000', '75,000 USD',
    '(1,200)', '12.5%'.  A column is converted only if at least `threshold` of its values parse
    (1.0 for columns we classified ourselves, 0.8 when a semantic profile asked for it).
    """

    def __init__(
        self,
        casing: str = "preserve",              # "preserve" | "lower" | "title" | "upper"
        lowercase: bool | None = None,
        strip_whitespace: bool = True,
        collapse_whitespace: bool = True,
        normalize_unicode: bool = True,
        unicode_form: str = "NFKC",
        remove_accents: bool = False,
        normalize_punctuation: bool = False,
        missing_markers: Iterable[str] | None = None,
        normalize_booleans: bool = True,
        normalize_dates: bool = False,
        normalize_numeric_strings: bool = True,
        columns: list[str] | None = None,
    ):
        if lowercase is True:
            casing = "lower"
        if unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError(f"Invalid Unicode normalization form: {unicode_form}")
        if casing not in {"preserve", "lower", "title", "upper"}:
            raise ValueError("casing must be 'preserve', 'lower', 'title' or 'upper'.")
        self.casing = casing
        self.strip_whitespace = strip_whitespace
        self.collapse_whitespace = collapse_whitespace
        self.normalize_unicode = normalize_unicode
        self.unicode_form = unicode_form
        self.remove_accents = remove_accents
        self.normalize_punctuation = normalize_punctuation
        self.normalize_booleans = normalize_booleans
        self.normalize_dates = normalize_dates
        self.normalize_numeric_strings = normalize_numeric_strings
        self.columns = columns
        markers = missing_markers if missing_markers is not None else DEFAULT_MISSING_MARKERS
        self.missing_markers = {str(m).strip().casefold() for m in markers}
        self.report_ = pd.DataFrame()

    # ------------------------------------------------------------------
    def _normalize_text_value(self, val: str) -> str | None:
        """Scalar helper, called once per UNIQUE value. Returns None for 'missing'."""
        res = val
        if self.normalize_unicode:
            res = unicodedata.normalize(self.unicode_form, res)
        if self.remove_accents:
            res = "".join(c for c in unicodedata.normalize("NFD", res) if not unicodedata.combining(c))
        if self.strip_whitespace:
            res = res.strip()
        if self.collapse_whitespace:
            res = re.sub(r"\s+", " ", res)
        if self.normalize_punctuation:
            res = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", res)).strip()
        if self.casing == "lower":
            res = res.casefold()
        elif self.casing == "title":
            res = res.title()
        elif self.casing == "upper":
            res = res.upper()
        if res.strip().casefold() in self.missing_markers:
            return None
        return res

    def _normalize_text(self, work: pd.Series, column: str) -> tuple[pd.Series, list[dict]]:
        counts = work.value_counts(dropna=True)
        repl: dict[str, str] = {}
        to_null: list[str] = []
        rows: list[dict] = []
        for orig, cnt in counts.items():
            if not isinstance(orig, str):
                continue
            norm = self._normalize_text_value(orig)
            if norm == orig:
                continue
            if norm is None:
                to_null.append(orig)
                op, detail = "missing_token_to_null", "placeholder token treated as missing"
            else:
                repl[orig] = norm
                op = "text_normalization"
                detail = "whitespace" if " ".join(orig.split()) == norm else "unicode/punctuation/casing"
            rows.append({"stage": "normalization", "column": column, "operation": op,
                         "original_value": orig, "new_value": norm, "occurrences": int(cnt),
                         "confidence": 1.0, "method": "rule", "detail": detail})
        new = apply_replacements(work, repl)
        if to_null:
            new = new.mask(work.isin(to_null), np.nan)
        return new, rows

    # ------------------------------------------------------------------
    def normalize_series(
        self, series: pd.Series, kind: str | None = None, column: str = "",
        threshold: float = 1.0, force: bool = False,
    ) -> tuple[pd.Series, list[dict]]:
        if series.empty or kind in NATIVE_KINDS:
            return series.copy(), []
        if kind is None and not (series.dtype == object or pd.api.types.is_string_dtype(series)
                                 or isinstance(series.dtype, pd.CategoricalDtype)):
            return series.copy(), []

        work = to_object(series)
        try:
            new, rows = self._normalize_text(work, column)
        except TypeError:  # unhashable values (lists/dicts) - leave column alone
            return series.copy(), []

        coerce = {"boolean_string": "boolean", "numeric_string": "numeric", "datetime_string": "datetime"}.get(kind or "")
        if coerce == "boolean" and self.normalize_booleans:
            new, extra = self._to_boolean(new, column)
            rows += extra
        elif coerce == "numeric" and (self.normalize_numeric_strings or force):
            new, extra = self._to_numeric(new, column, threshold)
            rows += extra
        elif coerce == "datetime" and (self.normalize_dates or force):
            new, extra = self._to_datetime(new, column, threshold)
            rows += extra
        return new, rows

    def _to_boolean(self, s: pd.Series, column: str):
        uniq = s.dropna().unique()
        mapping = {}
        for u in uniq:
            t = str(u).strip().casefold()
            if t in BOOL_TRUE:
                mapping[u] = True
            elif t in BOOL_FALSE:
                mapping[u] = False
            else:
                return s, []  # unknown token -> do not coerce
        out = s.map(mapping).astype("boolean")
        row = {"stage": "normalization", "column": column, "operation": "dtype_coercion",
               "original_value": "text yes/no tokens", "new_value": "boolean",
               "occurrences": int(s.notna().sum()), "confidence": 1.0, "method": "rule",
               "detail": f"mapped {sorted(map(str, mapping))} -> True/False"}
        return out, [row]

    def _to_numeric(self, s: pd.Series, column: str, threshold: float):
        counts = s.dropna().value_counts()
        if counts.empty:
            return s, []
        parsed = {u: parse_formatted_number(u) for u in counts.index}
        ok_rows = sum(int(c) for u, c in counts.items() if not np.isnan(parsed[u]))
        total = int(counts.sum())
        rate = ok_rows / total
        if rate < threshold or ok_rows == 0:
            return s, [{"stage": "normalization", "column": column, "operation": "dtype_coercion_rejected",
                        "original_value": "numbers stored as text", "new_value": "unchanged",
                        "occurrences": total, "confidence": round(rate, 4), "method": "rule",
                        "detail": f"only {rate:.0%} of values parse as numbers (need {threshold:.0%})"}]
        out = s.map(parsed).astype("float64")
        if out.notna().all() and (out % 1 == 0).all():
            out = out.astype("int64")
        lost = total - ok_rows
        row = {"stage": "normalization", "column": column, "operation": "dtype_coercion",
               "original_value": "numbers stored as text", "new_value": str(out.dtype),
               "occurrences": total, "confidence": round(rate, 4), "method": "rule",
               "detail": (f"{lost} unparseable value(s) became missing" if lost else "")}
        return out, [row]

    def _to_datetime(self, s: pd.Series, column: str, threshold: float):
        counts = s.dropna().value_counts()
        if counts.empty:
            return s, []
        uniq = pd.Series(list(counts.index), dtype=object)
        try:
            parsed = pd.to_datetime(uniq, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(uniq, errors="coerce")
        lookup = dict(zip(uniq, parsed))
        total = int(counts.sum())
        ok_rows = sum(int(c) for u, c in counts.items() if pd.notna(lookup[u]))
        rate = ok_rows / total
        if rate < threshold or ok_rows == 0:
            return s, [{"stage": "normalization", "column": column, "operation": "dtype_coercion_rejected",
                        "original_value": "dates stored as text", "new_value": "unchanged",
                        "occurrences": total, "confidence": round(rate, 4), "method": "rule",
                        "detail": f"only {rate:.0%} of values parse as dates (need {threshold:.0%})"}]
        out = pd.to_datetime(s.map(lookup))
        row = {"stage": "normalization", "column": column, "operation": "dtype_coercion",
               "original_value": "dates stored as text", "new_value": "datetime64",
               "occurrences": total, "confidence": round(rate, 4), "method": "rule",
               "detail": (f"{total - ok_rows} unparseable value(s) became missing" if ok_rows < total else "")}
        return out, [row]

    # ------------------------------------------------------------------
    def transform(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        column_roles: dict[str, str] | None = None,   # kept for backward compatibility (unused)
        column_kinds: dict[str, str] | None = None,
        column_options: dict[str, dict] | None = None,   # {col: {"threshold": 0.8, "force": True}}
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        result = df.copy(deep=True)
        selected = columns if columns is not None else self.columns
        if selected is None:
            selected = list(df.columns)
        kinds = column_kinds or {}
        opts = column_options or {}
        audit: list[dict] = []
        for col in selected:
            if col not in df.columns:
                continue
            o = opts.get(col, {})
            new, rows = self.normalize_series(df[col], kind=kinds.get(col), column=col,
                                              threshold=o.get("threshold", 1.0), force=o.get("force", False))
            result[col] = new
            audit += rows
        audit_df = make_audit(audit)
        self.report_ = self._summarise(audit_df)
        return result, audit_df

    @staticmethod
    def _summarise(audit: pd.DataFrame) -> pd.DataFrame:
        """SENSE-style report: column, action, changed_values."""
        if audit is None or audit.empty:
            return pd.DataFrame(columns=["column", "action", "changed_values"])
        g = audit.groupby("column")
        rows = []
        for col, sub in g:
            by_op = sub.groupby("operation")["occurrences"].sum().sort_values(ascending=False)
            rows.append({"column": col, "action": by_op.index[0], "changed_values": int(by_op.sum())})
        return pd.DataFrame(rows, columns=["column", "action", "changed_values"])
