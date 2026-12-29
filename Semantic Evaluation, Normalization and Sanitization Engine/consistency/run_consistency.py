"""
Run the consistency pipeline on any CSV / Parquet / Excel file.

    python run_consistency.py data.csv --target price --out out/
    python run_consistency.py data.csv --no-embeddings          # lexical only
    python run_consistency.py --demo                            # synthetic messy dataset
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from consistency import (Canonicalizer, ConsistencyEngine, EntityMatcher, HarrierEmbedder,
                         LLMReviewer, Normalizer, ReviewQueue)


def make_demo(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    country = rng.choice(["United States", "Germany", "France", "India", "Brazil"], n, p=[.35, .2, .15, .2, .1])
    noisy = []
    for c in country:
        r = rng.random()
        noisy.append(c.upper() if r < .08 else c.lower() if r < .16 else f" {c}  " if r < .22
                     else c[:-1] if r < .26 else "USA" if (c == "United States" and r < .35) else c)
    return pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "country": noisy,
        "plan": rng.choice(["Plan A", "Plan B", "Plan C"], n),
        "grade": rng.choice(["Grade 1", "Grade 2", "Grade 3"], n),
        "is_active": rng.choice(["Yes", "no", "Y", "N", "TRUE", "false"], n),
        "age_text": rng.integers(18, 80, n).astype(str),
        "income": np.where(rng.random(n) < .1, "N/A", rng.integers(20, 200, n).astype(str)),
        "signup": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n), "D"),
        "comment": rng.choice(["great service, would recommend to anyone looking for reliable support quickly",
                               "slow response from the team during the holiday period and weekend hours"], n),
        "churn": rng.choice([0, 1], n),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--target", nargs="*", default=None)
    ap.add_argument("--out", default="consistency_out")
    ap.add_argument("--mode", default="safe", choices=["review_only", "safe", "balanced", "aggressive"])
    ap.add_argument("--policy", default=None, choices=[None, "conservative", "threshold", "aggressive"])
    ap.add_argument("--semantic-merge", type=float, default=0.93, help="cosine >= this may be auto-applied")
    ap.add_argument("--semantic-review", type=float, default=0.84, help="cosine below this is dropped; between the two -> review")
    ap.add_argument("--rival-band", type=float, default=0.05, help="bigger = stricter sibling check")
    ap.add_argument("--distinct-share", type=float, default=0.03, help="two values both >= this share of rows stay separate")
    ap.add_argument("--closed-vocab-max", type=int, default=12, help="max values for a column to count as a closed set")
    ap.add_argument("--closed-vocab-share", type=float, default=0.01, help="min row share of every value in a closed set")
    ap.add_argument("--review-min-rows", type=int, default=1, help="do not queue merges affecting fewer rows")
    ap.add_argument("--auto-min-confidence", type=float, default=0.85, help="used with --policy threshold")
    ap.add_argument("--llm-review", action="store_true", help="let a local LLM approve/reject queued merges")
    ap.add_argument("--llm-model", default="prism-ml/Ternary-Bonsai-4B-mlx-2bit")
    ap.add_argument("--llm-chat-template", action="store_true", help="wrap prompts in the model's chat template")
    ap.add_argument("--llm-max-items", type=int, default=None, help="only review the N highest-impact items")
    ap.add_argument("--llm-cache", default=".cache/llm_reviews.json")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--backend", default="mlx", choices=["mlx", "sentence_transformers"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--cache", default=".cache/embeddings.npz")
    ap.add_argument("--rules", default=".cache/canonical_rules.json", help="persistent learned rules")
    ap.add_argument("--queue", default=".cache/review_queue.json", help="persistent review queue")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if a.demo:
        df = make_demo()
    elif a.path:
        p = Path(a.path)
        df = (pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_excel(p) if p.suffix in {".xlsx", ".xls"}
              else pd.read_csv(p, keep_default_na=False, na_values=[""]))
    else:
        ap.error("give a data file or --demo")

    emb_kwargs = {"backend": a.backend, "cache_path": a.cache}
    if a.model:
        emb_kwargs["model_name"] = a.model
    engine = ConsistencyEngine(
        normalizer=Normalizer(),
        canonicalizer=Canonicalizer(rule_store_path=a.rules),
        entity_matcher=EntityMatcher(mode=a.mode, use_embeddings=not a.no_embeddings,
                                     semantic_merge=a.semantic_merge, semantic_review=a.semantic_review,
                                     rival_band=a.rival_band, distinct_share=a.distinct_share,
                                     closed_vocab_max_values=a.closed_vocab_max,
                                     closed_vocab_min_share=a.closed_vocab_share,
                                     review_min_rows=a.review_min_rows,
                                     embedder=None if a.no_embeddings else HarrierEmbedder(**emb_kwargs)),
        review_queue=ReviewQueue(persistence_path=a.queue),
        llm_reviewer=(LLMReviewer(model_name=a.llm_model, cache_path=a.llm_cache, max_items=a.llm_max_items,
                                  use_chat_template=a.llm_chat_template) if a.llm_review else None),
    )
    result = engine.run(df, target_column=a.target or ("churn" if a.demo else None),
                        auto_resolve_policy=a.policy, auto_resolve_min_confidence=a.auto_min_confidence)
    paths = engine.save_outputs(result, a.out)

    print(result["report_md"])
    print("Files written:")
    for k, v in paths.items():
        print(f"  {k:15s} {v}")


if __name__ == "__main__":
    main()
