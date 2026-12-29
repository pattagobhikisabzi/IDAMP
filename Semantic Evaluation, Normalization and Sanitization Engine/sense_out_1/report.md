# Consistency report  (2026-12-23 08:43)

- Rows x columns: **2938 x 22**; targets (untouched): ['Life expectancy ']
- Profiling: **provided by caller**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 114 new texts embedded, 79 served from cache**
- Cells changed: **32** across 1 columns; 3 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Country | name_like | True |  | True | True | 193.0 | 32 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 193 dis |
| Year | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Status | categorical | True |  | True | True | 2.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 2 disti |
| Adult Mortality | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| infant deaths | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Alcohol | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| percentage expenditure | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Hepatitis B | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Measles  | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
|  BMI  | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| under-five deaths  | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Polio | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Total expenditure | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Diphtheria  | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
|  HIV/AIDS | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| GDP | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Population | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
|  thinness  1-19 years | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
|  thinness 5-9 years | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Income composition of resources | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Schooling | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |

## Needs your decision

- `Country` - **merges_need_review**: 6 possible merges were NOT applied automatically (see review queue).

## Warnings

- `Country` - **possible_off_topic_values**: 1 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).

## Observations

- **llm_review**: LLM reviewed 6 queued merges: {'keep_separate': 6}.
- `Country` - **entity_resolution**: 193 -> 191 distinct values; 32 rows (1.1%) rewritten.
- `Country` - **similar_values_kept_separate**: 2 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `Country` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `Status` - **closed_vocabulary**: 2 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.

## Merged value groups (largest first)

| column | canonical | canonical_rows | n_variants_merged | variants | rows_affected | min_confidence | methods |
|---|---|---|---|---|---|---|---|
| Country | Gambia | 16 | 1 | Zambia (16) | 16 | 0.8333 | typo_edit_distance |
| Country | Iceland | 16 | 1 | Ireland (16) | 16 | 0.8571 | typo_edit_distance |

