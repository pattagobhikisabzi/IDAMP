# main.py

import pandas as pd

from consistency import (
    Normalizer,
    Canonicalizer,
    EntityMatcher,
    ReviewQueue,
    ConsistencyEngine,
)


# Sample dataset
df = pd.DataFrame({
    "product_name": [
        " iPhone 15 ",
        "SAMSUNG",
        "Samsung Electronics",
        "Apple",
        "APPLE",
        "Samsung",
    ],
    "country": [
        "USA",
        "U.S.A.",
        "United States",
        "India",
        "India",
        "US",
    ],
    "category": [
        " Electronics ",
        "ELECTRONICS",
        "electronics",
        "Mobile",
        "MOBILE",
        "Mobile",
    ],
})


# 1. Normalizer
normalizer = Normalizer(
    lowercase=True,
    strip_whitespace=True,
    collapse_whitespace=True,
    normalize_unicode=True,
)


# 2. Canonicalizer
canonicalizer = Canonicalizer(
    mappings={
        "country": {
            "usa": "United States",
            "u.s.a.": "United States",
            "us": "United States",
            "india": "India",
        },
        "category": {
            "electronics": "Electronics",
            "mobile": "Mobile",
        },
    }
)


# 3. Entity Matcher
entity_matcher = EntityMatcher(
    match_threshold=0.94,
    review_threshold=0.80,
    minimum_margin=0.05,
    auto_apply=True,
)


# 4. Review Queue
review_queue = ReviewQueue()


# 5. Consistency Engine
engine = ConsistencyEngine(
    normalizer=normalizer,
    canonicalizer=canonicalizer,
    entity_matcher=entity_matcher,
    review_queue=review_queue,
)


# Known reference entities
references = {
    "product_name": [
        "Apple",
        "Samsung Electronics",
        "iPhone 15",
    ]
}


# Execute
results = engine.run(
    df,
    columns=["product_name", "country", "category"],
    reference_values=references,
)


# Display results
print("\nOriginal Data:")
print(results["original_data"])

print("\nProcessed Data:")
print(results["processed_data"])

print("\nTransformation Audit:")
print(results["audit"])

print("\nPending Review:")
print(results["review_queue"])