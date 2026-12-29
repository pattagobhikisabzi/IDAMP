# Consistency report  (2026-12-25 00:18)

- Rows x columns: **610 x 7**; targets (untouched): ['Literacy']
- Profiling: **provided by caller**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 0 new texts embedded, 35 served from cache**
- Cells changed: **1220** across 2 columns; 3 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Ranking | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| District | identifier | True |  | False | False | 604.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 99% of  |
| State | categorical | True |  | True | True | 35.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 35 dist |
| Population | numeric_string | True | numeric | False | False | 610.0 | 610 | semantic profile (representation=formatted_numeric_string, scale=interval, role=feature):  |
| Growth | numeric_string | True | numeric | False | False | 552.0 | 610 | semantic profile (representation=formatted_numeric_string, scale=ratio, role=feature): num |
| Sex-Ratio | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |

## Warnings

- `State` - **possible_off_topic_values**: 1 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).

## Observations

- `District` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=feature): 99% of rows are distinct
- `Growth` - **dtype_coerced**: numbers stored as text -> float64
- `Population` - **dtype_coerced**: numbers stored as text -> int64
- `State` - **similar_values_kept_separate**: 13 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `State` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).

