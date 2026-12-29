# Consistency report  (2026-12-23 09:10)

- Rows x columns: **300153 x 12**; targets (untouched): ['price']
- Profiling: **provided by caller**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 1567 new texts embedded, 0 served from cache**
- Cells changed: **0** across 0 columns; 2 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Unnamed: 0 | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| airline | categorical | True |  | True | True | 6.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 6 disti |
| flight | categorical | True |  | True | True | 1561.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 1561 di |
| source_city | categorical | True |  | True | True | 6.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 6 disti |
| departure_time | categorical | True |  | True | True | 6.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 6 disti |
| stops | categorical | True |  | True | True | 3.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 3 disti |
| arrival_time | datetime_string | True | datetime | False | False | 6.0 | 0 | semantic profile (representation=datetime, scale=nominal, role=feature): dates stored as t |
| destination_city | categorical | True |  | True | True | 6.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 6 disti |
| class | categorical | True |  | True | True | 2.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 2 disti |
| duration | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| days_left | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |

## Warnings

- `arrival_time` - **dtype_coercion_rejected**: only 0% of values parse as dates (need 80%)

## Observations

- **shared_vocabulary**: Columns 'source_city' and 'destination_city' share 100% of their values; consider giving both the same `reference_values` so they are canonicalised identically.
- `airline` - **closed_vocabulary**: 6 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.
- `arrival_time` - **dates_stored_as_text**: Dates stored as text (parsed when the profile asks for it or Normalizer(normalize_dates=True)).
- `class` - **closed_vocabulary**: 2 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.
- `departure_time` - **similar_values_kept_separate**: 4 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `destination_city` - **closed_vocabulary**: 6 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.
- `source_city` - **closed_vocabulary**: 6 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.
- `stops` - **closed_vocabulary**: 3 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.

