from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import match_key

QUEUE_COLUMNS = ["review_id", "column", "original_value", "candidate_value", "confidence", "margin",
                 "method", "reason", "occurrences", "status", "decision", "approved_value", "reviewer"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewQueue:
    """
    Human-in-the-loop queue for merges the engine was not sure enough to apply.

    Status flow: pending_review -> approved | rejected -> applied
    * Re-running the pipeline never creates duplicate items.
    * Human rejections are remembered, so the same pair is not proposed again.
    * Automatic (headless) decisions are NOT remembered as human knowledge.
    * Approved decisions can be exported / promoted into permanent canonical rules.
    """

    def __init__(self, persistence_path: str | Path | None = None):
        self.records: list[dict] = []
        self._next_id = 1
        self.persistence_path = Path(persistence_path) if persistence_path else None
        if self.persistence_path and self.persistence_path.exists():
            self.load(self.persistence_path)

    # ------------------------------------------------------------------ add
    @staticmethod
    def _sig(rec: dict) -> tuple[str, str, str]:
        return (str(rec.get("column")), match_key(rec.get("original_value")), match_key(rec.get("candidate_value")))

    def add(self, records: pd.DataFrame | list[dict]) -> int:
        if isinstance(records, pd.DataFrame):
            records = records.to_dict("records")
        existing = {self._sig(r): r for r in self.records}
        added = 0
        for rec in records:
            sig = self._sig(rec)
            old = existing.get(sig)
            if old is not None:
                if old["status"] == "pending_review":
                    old["occurrences"] = rec.get("occurrences", old.get("occurrences"))
                elif old["status"] == "withdrawn" or (
                    old["status"] in {"rejected", "approved", "applied"}
                    and str(old.get("reviewer", "")).startswith("auto_")
                ):
                    old.update(status="pending_review", decision=None, reviewed_at=None, reviewer=None, approved_value=None)
                continue                       # human decisions are final
            item = dict(rec)
            item.update(review_id=self._next_id, created_at=_now(), reviewed_at=None,
                        decision=None, approved_value=None, reviewer=None)
            item.setdefault("status", "pending_review")
            self.records.append(item)
            existing[sig] = item
            self._next_id += 1
            added += 1
        self._persist()
        return added

    def annotate(self, review_id: int, **fields: Any) -> None:
        for rec in self.records:
            if rec["review_id"] == review_id:
                rec.update(fields)
                self._persist()
                return

    def ids_for(self, records: pd.DataFrame | list[dict]) -> set[int]:
        """review_ids of pending items matching the given proposals (used to scope one run)."""
        recs = records.to_dict("records") if isinstance(records, pd.DataFrame) else list(records)
        sigs = {self._sig(r) for r in recs}
        return {r["review_id"] for r in self.records if r["status"] == "pending_review" and self._sig(r) in sigs}

    def withdraw_stale(self, columns: set[str], current: pd.DataFrame | list[dict]) -> int:
        """
        Pending items of the columns just processed that the current run no longer proposes
        (e.g. after improving thresholds) are withdrawn so the queue never holds obsolete noise.
        """
        recs = current.to_dict("records") if isinstance(current, pd.DataFrame) else list(current)
        keep = {self._sig(r) for r in recs}
        n = 0
        for rec in self.records:
            if rec["status"] == "pending_review" and rec.get("column") in columns and self._sig(rec) not in keep:
                rec["status"], rec["reviewed_at"], rec["reviewer"] = "withdrawn", _now(), "system_stale"
                n += 1
        self._persist()
        return n

    def bulk_resolve(self, decision: str, columns=None, methods=None, min_confidence=None,
                     max_confidence=None, min_occurrences=None, max_occurrences=None, reviewer: str = "user") -> int:
        """Approve/reject every pending item matching ALL given filters, e.g.
        q.bulk_resolve("approve", methods={"typo_edit_distance"}, max_occurrences=5)."""
        n = 0
        for rec in list(self.records):
            if rec["status"] != "pending_review":
                continue
            conf, occ = float(rec.get("confidence") or 0), int(rec.get("occurrences") or 0)
            if ((columns is None or rec["column"] in set(columns))
                    and (methods is None or rec.get("method") in set(methods))
                    and (min_confidence is None or conf >= min_confidence)
                    and (max_confidence is None or conf <= max_confidence)
                    and (min_occurrences is None or occ >= min_occurrences)
                    and (max_occurrences is None or occ <= max_occurrences)):
                self.resolve(rec["review_id"], decision, reviewer=reviewer)
                n += 1
        return n

    # ------------------------------------------------------------------ read
    def _frame(self, recs: list[dict]) -> pd.DataFrame:
        if not recs:
            return pd.DataFrame(columns=QUEUE_COLUMNS)
        df = pd.DataFrame([r.copy() for r in recs])
        front = [c for c in QUEUE_COLUMNS if c in df.columns]
        return df[front + [c for c in df.columns if c not in front]]

    def get_pending(self) -> pd.DataFrame:
        return self._frame([r for r in self.records if r["status"] == "pending_review"])

    def get_all(self) -> pd.DataFrame:
        return self._frame(self.records)

    def rejected_pairs(self) -> set[tuple[str, str, str]]:
        """Pairs a HUMAN rejected - the matcher will not propose them again."""
        return {self._sig(r) for r in self.records
                if r["status"] == "rejected" and not str(r.get("reviewer", "")).startswith("auto_")}

    # ------------------------------------------------------------------ decide
    def resolve(self, review_id: int, decision: str, approved_value: Any = None, reviewer: str = "user") -> dict:
        if decision not in {"approve", "reject"}:
            raise ValueError("Decision must be 'approve' or 'reject'.")
        for rec in self.records:
            if rec["review_id"] == review_id:
                if rec["status"] != "pending_review":
                    raise ValueError(f"Review ID {review_id} has already been resolved.")
                rec["status"] = "approved" if decision == "approve" else "rejected"
                rec["decision"], rec["reviewer"], rec["reviewed_at"] = decision, reviewer, _now()
                if decision == "approve":
                    rec["approved_value"] = approved_value if approved_value is not None else rec.get("candidate_value")
                self._persist()
                return rec.copy()
        raise KeyError(f"Review ID {review_id} not found.")

    def resolve_many(self, decisions: dict[int, str], reviewer: str = "user") -> int:
        """{review_id: 'approve'|'reject'} in one call."""
        n = 0
        for rid, dec in decisions.items():
            self.resolve(rid, dec, reviewer=reviewer)
            n += 1
        return n

    def auto_resolve(self, policy: str = "conservative", min_confidence: float = 0.85,
                     review_ids: set[int] | None = None) -> int:
        """
        Headless resolution.  'conservative' rejects everything (data untouched),
        'aggressive' approves everything, 'threshold' approves confidence >= min_confidence.
        """
        if policy not in {"conservative", "aggressive", "threshold"}:
            raise ValueError("policy must be 'conservative', 'aggressive' or 'threshold'.")
        n = 0
        for rec in self.records:
            if rec["status"] != "pending_review" or (review_ids is not None and rec["review_id"] not in review_ids):
                continue
            conf = float(rec.get("confidence") or 0.0)
            approve = policy == "aggressive" or (policy == "threshold" and conf >= min_confidence)
            rec["status"] = "approved" if approve else "rejected"
            rec["decision"] = "approve" if approve else "reject"
            rec["reviewer"] = f"auto_{policy}"
            rec["reviewed_at"] = _now()
            if approve:
                rec["approved_value"] = rec.get("candidate_value")
            n += 1
        self._persist()
        return n

    def mark_applied(self, review_id: int) -> None:
        for rec in self.records:
            if rec["review_id"] == review_id and rec["status"] == "approved":
                rec["status"] = "applied"
        self._persist()

    # ------------------------------------------------------------------ rules
    def export_canonical_rules(self, human_only: bool = True) -> dict[str, dict[str, str]]:
        """{column: {original: approved}} from approved/applied items (human decisions by default)."""
        rules: dict[str, dict[str, str]] = {}
        for rec in self.records:
            if rec["status"] not in {"approved", "applied"} or rec.get("approved_value") is None:
                continue
            if human_only and str(rec.get("reviewer", "")).startswith("auto_"):
                continue
            rules.setdefault(rec["column"], {})[str(rec["original_value"]).strip()] = str(rec["approved_value"]).strip()
        return rules

    # ------------------------------------------------------------------ files
    def export_review_sheet(self, path: str | Path) -> Path:
        """CSV you can edit in Excel: fill `decision` with approve/reject (optionally `approved_value`)."""
        df = self.get_pending()
        if not df.empty:
            df = df.sort_values("occurrences", ascending=False)
        df["decision"] = ""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return out

    def import_review_sheet(self, path: str | Path, reviewer: str = "user") -> int:
        df = pd.read_csv(path)
        n = 0
        for _, row in df.iterrows():
            dec = str(row.get("decision", "")).strip().lower()
            if dec in {"approve", "reject"}:
                appr = row.get("approved_value")
                self.resolve(int(row["review_id"]), dec, None if pd.isna(appr) else appr, reviewer=reviewer)
                n += 1
        return n

    def _persist(self) -> None:
        if self.persistence_path:
            self.save(self.persistence_path)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2, ensure_ascii=False, default=str)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        with open(p, "r", encoding="utf-8") as f:
            self.records = json.load(f)
        if self.records:
            self._next_id = max(r.get("review_id", 0) for r in self.records) + 1

    def clear_resolved(self) -> None:
        self.records = [r for r in self.records if r["status"] == "pending_review"]
        self._persist()
