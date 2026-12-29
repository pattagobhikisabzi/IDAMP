# Consistency report  (2026-12-23 09:02)

- Rows x columns: **610 x 7**; targets (untouched): ['Literacy']
- Profiling: **provided by caller**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 35 new texts embedded, 0 served from cache**
- Cells changed: **0** across 0 columns; 1 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Ranking | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| District | identifier | True |  | False | False | 604.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=identifier): excl |
| State | categorical | True |  | True | True | 35.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 35 dist |
| Population | identifier | True |  | False | False | 610.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=identifier): excl |
| Growth | identifier | True |  | False | False | 552.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 90% of  |
| Sex-Ratio | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |

## Warnings

- `State` - **possible_off_topic_values**: 1 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).

## Observations

- `District` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=identifier): excluded role - cleanup only, never merged
- `Growth` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=feature): 90% of rows are distinct
- `Population` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=identifier): excluded role - cleanup only, never merged
- `State` - **similar_values_kept_separate**: 14 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `State` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).

