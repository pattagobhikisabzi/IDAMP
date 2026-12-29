from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

SEVERITY_ORDER = {"action": 0, "warning": 1, "info": 2}


def finding(severity: str, column: str | None, type_: str, message: str, **evidence: Any) -> dict:
    """severity: 'action' (needs a human), 'warning' (look at it), 'info'."""
    return {"severity": severity, "column": column, "type": type_, "message": message,
            "evidence": evidence or None}


def findings_frame(items: list[dict]) -> pd.DataFrame:
    cols = ["severity", "column", "type", "message", "evidence"]
    if not items:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(items)[cols]
    df["_o"] = df["severity"].map(SEVERITY_ORDER).fillna(9)
    return df.sort_values(["_o", "column"], kind="stable", na_position="first").drop(columns="_o").reset_index(drop=True)


def _md_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df is None or df.empty:
        return "_none_\n"
    df = df.head(max_rows).copy()
    df = df.astype(object).where(df.notna(), "")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ")[:90] for v in row) + " |")
    return "\n".join(lines) + "\n"


def render_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    out = [f"# Consistency report  ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n"]
    out.append(f"- Rows x columns: **{s['n_rows']} x {s['n_columns']}**; targets (untouched): {s['target_columns'] or 'none'}")
    out.append(f"- Profiling: **{s['profiling_status']}**")
    out.append(f"- Embeddings: **{s['embedding_status']}**")
    out.append(f"- Cells changed: **{s['cells_changed']}** across {s['columns_changed']} columns; "
               f"{s['audit_rows']} audit rows; {s['pending_reviews']} merges waiting for review\n")

    plan = result["column_plan"]
    if not plan.empty:
        keep = [c for c in ["column", "kind", "normalize", "coerce", "resolve_entities", "use_embeddings",
                            "n_unique", "cells_changed", "reason"] if c in plan.columns]
        out.append("## What was done to each column\n")
        out.append(_md_table(plan[keep], 200))

    fnd = result["findings"]
    for sev, title in [("action", "Needs your decision"), ("warning", "Warnings"), ("info", "Observations")]:
        sub = fnd[fnd["severity"] == sev] if not fnd.empty else fnd
        if sub is not None and not sub.empty:
            out.append(f"## {title}\n")
            for _, r in sub.iterrows():
                col = f"`{r['column']}` - " if isinstance(r["column"], str) and r["column"] else ""
                out.append(f"- {col}**{r['type']}**: {r['message']}")
            out.append("")

    cl = result["clusters"]
    if cl is not None and not cl.empty:
        out.append("## Merged value groups (largest first)\n")
        out.append(_md_table(cl.sort_values("rows_affected", ascending=False), 40))

    rq = result["review_queue"]
    if rq is not None and not rq.empty:
        out.append("## Pending review (top 40 by rows affected)\n")
        keep = [c for c in ["review_id", "column", "original_value", "candidate_value", "confidence", "method", "reason", "occurrences"] if c in rq.columns]
        out.append(_md_table(rq.sort_values("occurrences", ascending=False)[keep], 40))
    return "\n".join(out) + "\n"
