from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .embedder import EmbeddingUnavailable, HarrierEmbedder, knn_cosine
from .findings import finding
from .utils import (apply_replacements, char_ngrams, edit_distance, has_discriminator, lexical_sim,
                    list_conflict, make_audit, match_key, max_typo_edits, pick_representative, to_object)

log = logging.getLogger("consistency.entity")
_BIG = 10**12   # "infinite" frequency for reference (ground-truth) values


@dataclass
class EntityResult:
    df: pd.DataFrame
    reviews: pd.DataFrame
    audit: pd.DataFrame
    clusters: pd.DataFrame
    findings: list[dict] = field(default_factory=list)
    column_stats: list[dict] = field(default_factory=list)


class EntityMatcher:
    """
    Entity resolution for categorical-like columns, with or without a reference list.

    Pipeline per column (all on UNIQUE values, never on rows):
      1. key collision      'USA' / 'usa' / 'U.S.A.' -> one value        (always safe, auto)
      2. candidate search   exact cosine kNN on embeddings  +  char-trigram lexical index
      3. leader clustering  values processed by frequency; each value may join an already
                            established anchor, never chain through another variant
      4. guards             digits / single letters / negations differ -> different things;
                            two frequent values are two real categories (dropped, not queued);
                            siblings (Man/Woman, Austria/Australia) are detected and kept apart
      5. tiers              auto-apply only what is safe; everything else -> review queue

    Evidence that can merge two values (embedding similarity alone is NEVER enough to auto-merge):
      token_reorder       same words, different order
      typo_edit_distance  few character edits for the word length (Austria/Australia = 2 edits: not a typo)
      semantic(+lexical)  high cosine AND no 'rival' neighbours (a value that has several equally close
                          siblings is a category among siblings, not a variant)
    Closed vocabularies (<= closed_vocab_max_values values, every one >= closed_vocab_min_share of rows)
    only get case/spacing/punctuation merges.

    mode:
      'review_only' nothing fuzzy is auto-applied
      'safe'        (default) auto: key collision, typos, lexical+semantic agreement
      'balanced'    + semantic-only merges with high cosine and a clear margin
      'aggressive'  + every semantic match above `semantic_review`
    """

    def __init__(
        self,
        mode: str = "safe",
        lexical_merge: float = 0.90,
        lexical_review: float = 0.80,
        semantic_merge: float = 0.93,
        semantic_review: float = 0.84,
        minimum_margin: float = 0.02,
        use_embeddings: bool = True,
        embedder: HarrierEmbedder | None = None,
        max_embed_cardinality: int = 3000,
        max_resolve_cardinality: int = 20000,
        neighbors_k: int = 10,
        max_tokens_entity: int = 8,
        max_chars_entity: int = 60,
        distinct_share: float = 0.03,
        min_key_len_embed: int = 2,
        group_threshold: float = 0.80,
        outlier_z: float = -3.5,
        closed_vocab_max_values: int = 12,
        closed_vocab_min_share: float = 0.01,
        rival_band: float = 0.05,
        review_min_rows: int = 1,
    ):
        if mode not in {"review_only", "safe", "balanced", "aggressive"}:
            raise ValueError("mode must be review_only | safe | balanced | aggressive")
        if not 0 < lexical_review <= lexical_merge <= 1 or not 0 < semantic_review <= semantic_merge <= 1:
            raise ValueError("review thresholds must be <= merge thresholds.")
        self.mode = mode
        self.lexical_merge, self.lexical_review = lexical_merge, lexical_review
        self.semantic_merge, self.semantic_review = semantic_merge, semantic_review
        self.minimum_margin = minimum_margin
        self.use_embeddings = use_embeddings
        self._embedder = embedder
        self.max_embed_cardinality = max_embed_cardinality
        self.max_resolve_cardinality = max_resolve_cardinality
        self.neighbors_k = neighbors_k
        self.max_tokens_entity, self.max_chars_entity = max_tokens_entity, max_chars_entity
        self.distinct_share = distinct_share
        self.min_key_len_embed = min_key_len_embed
        self.group_threshold = group_threshold
        self.outlier_z = outlier_z
        self.closed_vocab_max_values = closed_vocab_max_values
        self.closed_vocab_min_share = closed_vocab_min_share
        self.rival_band = rival_band
        self.review_min_rows = review_min_rows
        self._emb_state: bool | None = None
        self.embedding_error: str | None = None

    # ------------------------------------------------------------------ embeddings
    @property
    def embedder(self) -> HarrierEmbedder:
        if self._embedder is None:
            self._embedder = HarrierEmbedder(lazy_load=True)
        return self._embedder

    def _embeddings_ok(self) -> bool:
        if not self.use_embeddings:
            return False
        if self._emb_state is None:
            try:
                self.embedder.ensure_ready()
                self._emb_state = True
            except EmbeddingUnavailable as exc:
                self._emb_state, self.embedding_error = False, str(exc)
                log.warning("Embeddings unavailable, continuing lexical-only: %s", exc)
        return bool(self._emb_state)

    def unload_embedder(self) -> None:
        if self._embedder is not None:
            self._embedder.unload()
            self._emb_state = None          # re-probe (reload) lazily on the next run

    def embedding_status(self) -> dict:
        stats = dict(self._embedder.stats) if self._embedder is not None else {}
        return {"enabled": self.use_embeddings, "available": self._emb_state, "error": self.embedding_error,
                "model": getattr(self._embedder, "model_name", None) if self._embedder else None, **stats}

    # ------------------------------------------------------------------ helpers
    def _is_narrative(self, v: str) -> bool:
        return len(v) > self.max_chars_entity or len(v.split()) > self.max_tokens_entity

    @staticmethod
    def _lexical_neighbors(keys: list[str], k: int, limit: int | None) -> list[list[int]]:
        """Char-trigram inverted index. Node i only sees higher-ranked nodes j < min(i, limit)."""
        n = len(keys)
        lim = n if limit is None else limit
        grams = [char_ngrams(x) for x in keys]
        inv: dict[str, list[int]] = defaultdict(list)
        for j in range(lim):
            for g in grams[j]:
                inv[g].append(j)
        cap = max(50, int(0.15 * lim))
        out: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            c: Counter = Counter()
            for g in grams[i]:
                p = inv.get(g)
                if p and len(p) <= cap:
                    c.update(p)
            bound = min(i, lim)
            out[i] = [j for j, _ in c.most_common() if j < bound][:k]
        return out

    def _judge(self, a: str, b: str, lex: float, sem: float | None, fa: int, fb: int,
               n_rows: int, rivals: int, ref_mode: bool) -> dict | None:
        """a = variant, b = anchor. Returns {tier: auto|review|reject, method, confidence, reason} or None."""
        if has_discriminator(a, b):
            return None
        reason = ""
        if not ref_mode:
            lo, hi = min(fa, fb), max(fa, fb)
            if lo >= max(3, self.distinct_share * n_rows) and lo / hi >= 0.2:
                if sem is not None and sem >= self.semantic_merge and rivals == 0:
                    # e.g. 'USA' vs 'United States': both common AND identical in meaning -> never auto, ask a reviewer
                    return {"tier": "review", "method": "semantic_frequent_pair", "confidence": round(float(sem), 4),
                            "reason": "both values are frequent but mean the same - please confirm"}
                return {"tier": "reject", "method": "both_frequent", "confidence": 0.0,
                        "reason": "both values are frequent: distinct categories"}
        shortest = min(len(a), len(b))
        if " ".join(sorted(a.split())) == " ".join(sorted(b.split())):
            tier, method, conf = "auto", "token_reorder", 0.98
        else:
            d = edit_distance(a, b, cap=4)
            if d <= max_typo_edits(a, b) and shortest >= 4:
                conf = round(1 - d / max(len(a), len(b)), 4)
                tier = "auto" if (d == 1 and shortest >= 6 and min(fa, fb) < 10) else "review"
                method = "typo_edit_distance"
                if sem is not None and sem < 0.5:
                    tier, reason = "review", "spelling is close but meaning is unrelated"
            elif sem is not None and sem >= self.semantic_review:
                if rivals > 0:
                    return {"tier": "reject", "method": "ambiguous_siblings", "confidence": round(float(sem), 4),
                            "reason": f"{rivals} other value(s) are equally close: a category among siblings"}
                if sem >= self.semantic_merge and lex >= 0.5:
                    tier, method = "auto", "semantic+lexical"
                elif sem >= self.semantic_merge:
                    tier = "auto" if self.mode in {"balanced", "aggressive"} else "review"
                    method = "semantic"
                else:
                    tier = "auto" if self.mode == "aggressive" else "review"
                    method = "semantic_low"
                conf = sem
            else:
                return None
        if tier == "auto" and self.mode == "review_only":
            tier = "review"
        return {"tier": tier, "method": method, "confidence": round(float(conf), 4), "reason": reason}

    # ------------------------------------------------------------------ one column
    def resolve_series(
        self,
        series: pd.Series,
        column: str,
        kind: str = "categorical",
        reference_values: Sequence[str] | None = None,
        allow_embeddings: bool = True,
        suppressed_pairs: set | frozenset = frozenset(),
    ) -> dict:
        res = {"series": series, "audit": [], "reviews": [], "clusters": [], "findings": [], "stats": {}, "keys": set()}
        work = to_object(series)
        counts = work.value_counts(dropna=True)
        n_rows = int(counts.sum())
        stats = {"column": column, "kind": kind, "n_nonnull": n_rows}
        res["stats"] = stats
        if n_rows == 0:
            return res

        str_counts = {v: int(c) for v, c in counts.items() if isinstance(v, str)}
        n_non_str = n_rows - sum(str_counts.values())
        if n_non_str:
            res["findings"].append(finding("warning", column, "mixed_types",
                                           f"{n_non_str} non-text values mixed into a text column; left untouched."))
        narrative = [v for v in str_counts if self._is_narrative(v)]
        for v in narrative:
            str_counts.pop(v)
        if narrative:
            ex = sorted(narrative, key=lambda x: -counts[x])[:5]
            res["findings"].append(finding(
                "warning", column, "narrative_text_in_categorical",
                f"{len(narrative)} long free-text values inside a categorical column were excluded from merging.",
                examples=[e[:70] for e in ex]))

        refs = list(dict.fromkeys(str(r).strip() for r in (reference_values or []) if str(r).strip()))
        if len(str_counts) < 2 and not refs:
            return res
        stats["n_unique_before"] = len(str_counts)

        groups: dict[str, list[str]] = defaultdict(list)
        for v in str_counts:
            groups[match_key(v)].append(v)
        if len(groups) > self.max_resolve_cardinality:
            res["findings"].append(finding("warning", column, "too_many_distinct_values",
                                           f"{len(groups)} distinct values > {self.max_resolve_cardinality}; entity resolution skipped."))
            return res
        rep = {k: pick_representative(vs, str_counts) for k, vs in groups.items()}
        F = {k: sum(str_counts[v] for v in vs) for k, vs in groups.items()}

        fuzzy = True
        if (not refs and len(groups) <= self.closed_vocab_max_values
                and min(F.values()) / n_rows >= self.closed_vocab_min_share):
            fuzzy = False       # small, well-populated set of categories: only case/spacing merges
            res["findings"].append(finding(
                "info", column, "closed_vocabulary",
                f"{len(groups)} values, each >= {self.closed_vocab_min_share:.0%} of rows: treated as real categories, "
                "only case/spacing/punctuation variants merged.", values=sorted(F, key=F.get, reverse=True)[:12]))
        stats["fuzzy_matching"] = fuzzy

        # ---- node list: references first (ground truth), then data keys by frequency
        ref_by_key: dict[str, str] = {}
        for r in refs:
            ref_by_key.setdefault(match_key(r), r)
        ref_keys = list(ref_by_key)
        R = len(ref_keys)
        data_keys = sorted((k for k in groups if k not in ref_by_key), key=lambda k: (-F[k], k))
        nodes = ref_keys + data_keys
        text = [ref_by_key[k] for k in ref_keys] + [rep[k] for k in data_keys]
        freq = [_BIG] * R + [F[k] for k in data_keys]
        node_of = {k: i for i, k in enumerate(nodes)}
        res["keys"] = set(groups)

        # ---- embeddings only for eligible unique keys
        elig = [i for i, k in enumerate(nodes) if len(k) >= self.min_key_len_embed]
        use_emb = fuzzy and allow_embeddings and 2 <= len(elig) <= self.max_embed_cardinality and self._embeddings_ok()
        E, pos, sem_nb, sem_any = None, {}, defaultdict(list), defaultdict(list)
        top1: list[float] = []
        if use_emb:
            try:
                E = self.embedder.embed([text[i] for i in elig])
                pos = {node: r for r, node in enumerate(elig)}
                lim = sum(1 for i in elig if i < R) if R else None
                idx, sim = knn_cosine(E, self.neighbors_k, causal_limit=lim)
                for r, node in enumerate(elig):
                    for j, s in zip(idx[r], sim[r]):
                        if j >= 0:
                            sem_nb[node].append(elig[j])
                    if node >= R and idx[r][0] >= 0:
                        top1.append(float(sim[r][0]))
                idx2, sim2 = knn_cosine(E, self.neighbors_k, causal=False)    # any-frequency neighbours (rivals)
                for r, node in enumerate(elig):
                    for j, sv in zip(idx2[r], sim2[r]):
                        if j >= 0:
                            sem_any[node].append((elig[j], float(sv)))
                stats["n_embedded"] = len(elig)
            except Exception as exc:  # genuine bug or backend failure: report, don't hide
                use_emb, E = False, None
                log.exception("Embedding failed for column %s", column)
                res["findings"].append(finding("warning", column, "embedding_failed",
                                               f"Embedding step failed ({type(exc).__name__}: {exc}); used lexical matching only."))
        stats["used_embeddings"] = bool(use_emb)
        if top1:
            q = np.quantile(top1, [0.5, 0.9, 0.99])
            stats["top1_cosine_p50_p90_p99"] = [round(float(x), 3) for x in q]

        lex_nb = self._lexical_neighbors(nodes, self.neighbors_k, R if R else None) if fuzzy else [[] for _ in nodes]

        def sem_pair(i: int, j: int) -> float | None:
            if E is None or i not in pos or j not in pos:
                return None
            return float(E[pos[i]] @ E[pos[j]])

        def count_rivals(i: int, r: int, s_ir: float | None) -> int:
            """Other values about as close to i as the candidate anchor is, and not part of its cluster."""
            if s_ir is None:
                return 0
            n = 0
            for u, s_iu in sem_any.get(i, []):
                if u in (i, r) or (u < i and root[u] == r) or s_iu < s_ir - self.rival_band:
                    continue
                s_ur = sem_pair(u, r)
                if s_ur is not None and s_ur >= self.semantic_merge:
                    continue            # u is itself another spelling of the anchor, not a rival
                if s_ur is None or s_iu >= s_ur - 0.01:
                    n += 1
            return n

        # ---- leader clustering
        root = list(range(len(nodes)))
        decided: dict[int, dict] = {}
        reviews_raw: list[tuple[int, int, dict, float]] = []
        rejected: list[tuple[int, int, dict, float]] = []
        ref_mode = R > 0
        for i in range(R, len(nodes)) if fuzzy else []:
            cand_nodes = set(sem_nb.get(i, [])) | set(lex_nb[i])
            roots = {root[j] for j in cand_nodes}
            best, best_rank, best_r, worst = None, None, None, None
            for r in roots:
                if list_conflict(text[i], text[r]):
                    continue            # different multi-select / list answers
                lx = lexical_sim(nodes[i], nodes[r])
                sm = sem_pair(i, r)
                j = self._judge(nodes[i], nodes[r], lx, sm, freq[i], freq[r], n_rows,
                                count_rivals(i, r, sm) if sm is not None else 0, ref_mode)
                if j is None:
                    continue
                if j["tier"] == "reject":
                    if worst is None or j["confidence"] > worst[0]["confidence"]:
                        worst = (j, r)
                    continue
                rank = (j["tier"] == "auto", j["confidence"])
                if best_rank is None or rank > best_rank:
                    best, best_rank, best_r = j, rank, r
            if best is None:
                if worst is not None:
                    rejected.append((i, worst[1], worst[0], freq[i]))
                continue
            if best["tier"] == "auto":
                root[i] = best_r
                decided[i] = best
            elif ((column, nodes[i], nodes[best_r]) not in suppressed_pairs and freq[i] >= self.review_min_rows):
                reviews_raw.append((i, best_r, best, freq[i]))

        # ---- build replacements + audit + clusters
        repl: dict[str, str] = {}
        cluster_acc: dict[str, dict] = {}
        for k, vs in groups.items():
            i = node_of[k]
            r = root[i]
            target = text[r]
            info = decided.get(i)
            for v in vs:
                if v == target:
                    continue
                if r == i:
                    method, conf, op = "key_collision", 1.0, "case_punct_variant"
                    detail = "exact match to reference" if i < R else "case/punctuation/spacing variant"
                else:
                    method, conf, op, detail = info["method"], info["confidence"], "entity_merge", info.get("reason", "")
                repl[v] = target
                res["audit"].append({"stage": "entity_resolution", "column": column, "operation": op,
                                     "original_value": v, "new_value": target, "occurrences": str_counts[v],
                                     "confidence": conf, "method": method, "detail": detail})
                c = cluster_acc.setdefault(target, {"variants": [], "rows": 0, "confs": [], "methods": set()})
                c["variants"].append((v, str_counts[v]))
                c["rows"] += str_counts[v]
                c["confs"].append(conf)
                c["methods"].add(method)
        for target, c in cluster_acc.items():
            c["variants"].sort(key=lambda t: -t[1])
            res["clusters"].append({
                "column": column, "canonical": target,
                "canonical_rows": str_counts.get(target, 0),
                "n_variants_merged": len(c["variants"]),
                "variants": " | ".join(f"{v} ({n})" for v, n in c["variants"][:15]),
                "rows_affected": c["rows"], "min_confidence": round(min(c["confs"]), 4),
                "methods": ",".join(sorted(c["methods"])),
            })

        for i, r, j, f in reviews_raw:
            res["reviews"].append({
                "column": column, "original_value": text[i], "candidate_value": text[r],
                "confidence": j["confidence"], "method": j["method"],
                "reason": j["reason"] or "below auto-apply threshold", "occurrences": int(f),
                "status": "pending_review",
            })

        res["series"] = apply_replacements(work, repl)
        after = {repl.get(v, v) for v in str_counts}
        rows_changed = sum(str_counts[v] for v in repl)
        stats.update(n_unique_after=len(after), values_merged=len(repl), rows_changed=rows_changed,
                     pending_reviews=len(reviews_raw))
        if repl:
            res["findings"].append(finding(
                "info", column, "entity_resolution",
                f"{len(str_counts)} -> {len(after)} distinct values; {rows_changed} rows ({rows_changed / n_rows:.1%}) rewritten.",
                top_clusters=[(c["canonical"], c["n_variants_merged"]) for c in
                              sorted(res["clusters"], key=lambda x: -x["rows_affected"])[:5]]))
        stats["kept_separate_pairs"] = len(rejected)
        if rejected:
            top = sorted(rejected, key=lambda t: -t[3])[:6]
            res["findings"].append(finding(
                "info", column, "similar_values_kept_separate",
                f"{len(rejected)} similar-looking value pairs were deliberately NOT merged "
                "(frequent categories, close siblings, or non-typo spellings).",
                examples=[(text[i], text[r], j["method"], int(f)) for i, r, j, f in top]))
        if reviews_raw:
            res["findings"].append(finding(
                "action", column, "merges_need_review",
                f"{len(reviews_raw)} possible merges were NOT applied automatically (see review queue).",
                examples=[(text[i], text[r], j["confidence"]) for i, r, j, _ in reviews_raw[:5]]))

        if E is not None:
            self._semantic_findings(res, column, nodes, text, freq, root, elig, pos, E, n_rows, R)
        return res

    # ------------------------------------------------------------------ embedding-based insights
    def _semantic_findings(self, res, column, nodes, text, freq, root, elig, pos, E, n_rows, R):
        anchors = [i for i in elig if i >= R and root[i] == i]
        if len(anchors) < 8:
            return
        A = E[[pos[i] for i in anchors]]
        w = np.array([freq[i] for i in anchors], dtype=np.float64)
        centroid = (A * w[:, None]).sum(0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        sims = A @ centroid
        med = float(np.median(sims))
        mad = float(np.median(np.abs(sims - med)))
        z = (sims - med) / (1.4826 * mad + 1e-6)
        odd = [(text[anchors[t]], int(w[t]), round(float(z[t]), 1)) for t in np.argsort(z)
               if z[t] <= self.outlier_z and w[t] / n_rows <= 0.02][:10]
        if odd:
            res["findings"].append(finding(
                "warning", column, "possible_off_topic_values",
                f"{len(odd)} rare values are semantically far from the rest of the column "
                "(possible wrong-column or junk entries).", values=odd))
        if 6 <= len(anchors) <= 1000:
            order = np.argsort(-w)
            leaders: list[int] = []
            members: dict[int, list[int]] = {}
            for t in order:
                if leaders:
                    s = A[leaders] @ A[t]
                    b = int(np.argmax(s))
                    if s[b] >= self.group_threshold:
                        members[leaders[b]].append(int(t))
                        continue
                leaders.append(int(t))
                members[int(t)] = [int(t)]
            groups = sorted((m for m in members.values() if len(m) > 1), key=len, reverse=True)[:5]
            if groups:
                res["findings"].append(finding(
                    "info", column, "semantic_groups",
                    "Distinct values that sit close together in meaning (NOT merged; useful for "
                    "grouping / hierarchical encoding).",
                    groups=[[text[anchors[t]] for t in g][:8] for g in groups]))

    # ------------------------------------------------------------------ whole frame
    def transform(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        column_kinds: dict[str, str] | None = None,
        embed_columns: set[str] | None = None,
        reference_values: dict[str, Sequence[str]] | None = None,
        suppressed_pairs: set | None = None,
        column_roles: dict[str, str] | None = None,   # backward compatibility (unused)
    ) -> EntityResult:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        result = df.copy(deep=True)
        refs = reference_values or {}
        kinds = column_kinds or {}
        targets = columns if columns is not None else list(df.columns)
        audits, reviews, clusters, findings, stats, keysets = [], [], [], [], [], {}

        for col in targets:
            if col not in df.columns:
                continue
            out = self.resolve_series(
                result[col], col, kind=kinds.get(col, "categorical"),
                reference_values=refs.get(col),
                allow_embeddings=(embed_columns is None or col in embed_columns),
                suppressed_pairs=suppressed_pairs or frozenset(),
            )
            result[col] = out["series"]
            audits += out["audit"]
            reviews += out["reviews"]
            clusters += out["clusters"]
            findings += out["findings"]
            stats.append(out["stats"])
            if out["keys"]:
                keysets[col] = out["keys"]

        if self.use_embeddings and self._emb_state is False:
            findings.append(finding("warning", None, "embeddings_unavailable",
                                    f"Embedding model could not be loaded; only lexical matching ran. {self.embedding_error}"))

        cols = list(keysets)
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                ka, kb = keysets[cols[a]], keysets[cols[b]]
                if min(len(ka), len(kb)) < 3:
                    continue
                jac = len(ka & kb) / len(ka | kb)
                if jac >= 0.5:
                    findings.append(finding(
                        "info", None, "shared_vocabulary",
                        f"Columns '{cols[a]}' and '{cols[b]}' share {jac:.0%} of their values; consider giving both "
                        "the same `reference_values` so they are canonicalised identically."))

        return EntityResult(
            df=result,
            reviews=pd.DataFrame(reviews),
            audit=make_audit(audits),
            clusters=pd.DataFrame(clusters),
            findings=findings,
            column_stats=stats,
        )
