# Consistency report  (2026-12-09 03:27)

- Rows x columns: **27940 x 18**; targets (untouched): none
- Profiling: **auto-run profiling.semantic_profiler**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 0 new texts embedded, 1347 served from cache**
- Cells changed: **45803** across 9 columns; 9059 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Timestamp | datetime_string | True | datetime | False | False | 25158.0 | 0 | values parse as dates stored as text |
| How old are you? | code | True |  | False | False | 7.0 | 0 | digit-heavy single tokens (codes/zip/ids) - never fuzzy-merged |
| What industry do you work in? | categorical | True |  | True | True | 1122.0 | 620 | 1122 distinct values - entity resolution eligible |
| Job title | name_like | True |  | True | False | 13352.0 | 6997 | 13352 distinct short strings - lexical-first entity resolution; embeddings skipped (11949  |
| If your job title needs additional context, please clarify here: | free_text | True |  | False | False | 6913.0 | 1412 | long multi-word text - whitespace/unicode cleanup only |
| What is your annual salary? (You'll indicate the currency in a later question. If you are  | numeric_string | True | numeric | False | False | 4284.0 | 27940 | all values parse as numbers stored as text |
| How much additional monetary compensation do you get, if any (for example, bonuses or over | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Please indicate the currency | categorical | True |  | True | True | 11.0 | 0 | 11 distinct values - entity resolution eligible |
| If "Other," please indicate the currency here:  | identifier | True |  | False | False | 105.0 | 26 | high-cardinality short text - treated as identifier |
| If your income needs additional context, please provide it here: | free_text | True |  | False | False | 2952.0 | 642 | long multi-word text - whitespace/unicode cleanup only |
| What country do you work in? | categorical | True |  | True | True | 307.0 | 3800 | 307 distinct values - entity resolution eligible |
| If you're in the U.S., what state do you work in? | categorical | True |  | True | True | 131.0 | 171 | 131 distinct values - entity resolution eligible |
| What city do you work in? | name_like | True |  | True | False | 4205.0 | 4195 | 4205 distinct short strings - lexical-first entity resolution; embeddings skipped (3774 >  |
| How many years of professional work experience do you have overall? | categorical | True |  | True | True | 8.0 | 0 | 8 distinct values - entity resolution eligible |
| How many years of professional work experience do you have in your field? | categorical | True |  | True | True | 8.0 | 0 | 8 distinct values - entity resolution eligible |
| What is your highest level of education completed? | ordinal | True |  | False | False | 6.0 | 0 | profiler role 'ordered_category' says ordinal |
| What is your gender? | categorical | True |  | True | True | 5.0 | 0 | 5 distinct values - entity resolution eligible |
| What is your race? (Choose all that apply.) | categorical | True |  | True | True | 48.0 | 0 | 48 distinct values - entity resolution eligible |

## Needs your decision

- `Job title` - **merges_need_review**: 4 possible merges were NOT applied automatically (see review queue).
- `What city do you work in?` - **merges_need_review**: 31 possible merges were NOT applied automatically (see review queue).
- `What country do you work in?` - **merges_need_review**: 11 possible merges were NOT applied automatically (see review queue).
- `What industry do you work in?` - **merges_need_review**: 52 possible merges were NOT applied automatically (see review queue).
- `What is your gender?` - **merges_need_review**: 1 possible merges were NOT applied automatically (see review queue).

## Warnings

- `If you're in the U.S., what state do you work in?` - **narrative_text_in_categorical**: 3 long free-text values inside a categorical column were excluded from merging.
- `Job title` - **narrative_text_in_categorical**: 32 long free-text values inside a categorical column were excluded from merging.
- `What city do you work in?` - **narrative_text_in_categorical**: 55 long free-text values inside a categorical column were excluded from merging.
- `What country do you work in?` - **narrative_text_in_categorical**: 11 long free-text values inside a categorical column were excluded from merging.
- `What country do you work in?` - **possible_off_topic_values**: 6 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).
- `What industry do you work in?` - **narrative_text_in_categorical**: 18 long free-text values inside a categorical column were excluded from merging.
- `What industry do you work in?` - **possible_off_topic_values**: 1 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).
- `What is your race? (Choose all that apply.)` - **narrative_text_in_categorical**: 36 long free-text values inside a categorical column were excluded from merging.

## Observations

- **shared_vocabulary**: Columns 'How many years of professional work experience do you have overall?' and 'How many years of professional work experience do you have in your field?' share 100% of their values; consider giving both the same `reference_values` so they are canonicalised identically.
- **llm_review**: LLM reviewed 99 queued merges: {'keep_separate': 90, 'merge': 9}.
- `How many years of professional work experience do you have in your field?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `How many years of professional work experience do you have overall?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `How old are you?` - **code_left_alone**: digit-heavy single tokens (codes/zip/ids) - never fuzzy-merged
- `If "Other," please indicate the currency here: ` - **identifier_left_alone**: high-cardinality short text - treated as identifier
- `If "Other," please indicate the currency here: ` - **missing_tokens_nulled**: 13 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `If you're in the U.S., what state do you work in?` - **entity_resolution**: 128 -> 126 distinct values; 171 rows (0.7%) rewritten.
- `If you're in the U.S., what state do you work in?` - **similar_values_kept_separate**: 9 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `If you're in the U.S., what state do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `If your income needs additional context, please provide it here:` - **free_text_left_alone**: long multi-word text - whitespace/unicode cleanup only
- `If your income needs additional context, please provide it here:` - **missing_tokens_nulled**: 15 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `If your job title needs additional context, please clarify here:` - **free_text_left_alone**: long multi-word text - whitespace/unicode cleanup only
- `If your job title needs additional context, please clarify here:` - **missing_tokens_nulled**: 17 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `Job title` - **missing_tokens_nulled**: 4 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `Job title` - **entity_resolution**: 13319 -> 10870 distinct values; 4281 rows (15.3%) rewritten.
- `Please indicate the currency` - **similar_values_kept_separate**: 1 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `Please indicate the currency` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `Timestamp` - **dates_stored_as_text**: Dates stored as text (parsed only if Normalizer(normalize_dates=True)).
- `What city do you work in?` - **missing_tokens_nulled**: 130 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `What city do you work in?` - **entity_resolution**: 4147 -> 3441 distinct values; 1485 rows (5.3%) rewritten.
- `What country do you work in?` - **missing_tokens_nulled**: 1 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `What country do you work in?` - **entity_resolution**: 295 -> 175 distinct values; 2171 rows (7.8%) rewritten.
- `What country do you work in?` - **similar_values_kept_separate**: 9 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What country do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `What industry do you work in?` - **entity_resolution**: 1104 -> 882 distinct values; 365 rows (1.3%) rewritten.
- `What industry do you work in?` - **similar_values_kept_separate**: 155 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What industry do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `What is your annual salary? (You'll indicate the currency in a later question. If you are part-time or hourly, please enter an annualized equivalent -- what you would earn if you worked the job 40 hours a week, 52 weeks a year.)` - **dtype_coerced**: numbers stored as text -> int64
- `What is your gender?` - **similar_values_kept_separate**: 1 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What is your race? (Choose all that apply.)` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).

## Merged value groups (largest first)

| column | canonical | canonical_rows | n_variants_merged | variants | rows_affected | min_confidence | methods |
|---|---|---|---|---|---|---|---|
| What country do you work in? | US | 2624 | 8 | U.S. (596) / Us (110) / us (36) / U.S (21) / U.s. (3) / u.s. (2) / U.S> (1) / uS (1) | 770 | 1.0 | key_collision |
| What country do you work in? | USA | 8383 | 8 | Usa (464) / usa (183) / U.S.A. (47) / U.S.A (9) / UsA (1) / uSA (1) / U.s.a. (1) / U.SA (1 | 707 | 1.0 | key_collision |
| What country do you work in? | United States | 9623 | 35 | United states (219) / united states (119) / United State (19) / Unites States (14) / Unite | 435 | 0.8462 | key_collision,typo_edit_distance |
| What city do you work in? | Washington, DC | 260 | 10 | Washington DC (162) / Washington, D.C. (33) / Washington D.C. (15) / washington dc (5) / W | 222 | 1.0 | key_collision |
| Job title | Project Manager | 254 | 7 | Product Manager (130) / Project manager (39) / Product manager (15) / product manager (3)  | 191 | 0.8667 | key_collision,typo_edit_distance |
| If you're in the U.S., what state do you work in? | North Carolina | 600 | 1 | South Carolina (146) | 146 | 0.8571 | typo_edit_distance |
| Job title | Software Engineer | 305 | 7 | Software engineer (69) / Software Engineer II (30) / software engineer (18) / Sr. Software | 133 | 0.85 | key_collision,typo_edit_distance |
| What country do you work in? | UK | 595 | 4 | Uk (91) / U.K. (11) / uk (5) / U.K (1) | 108 | 1.0 | key_collision |
| Job title | Senior Project Manager | 46 | 10 | Senior Product Manager (32) / Senior project manager (7) / Senior IT Project Manager (4) / | 56 | 0.8696 | key_collision,token_reorder,typo_edit_distance |
| What city do you work in? | Arlington | 121 | 7 | Burlington (45) / Farmington (3) / arlington (2) / Barrington (2) / ARLINGTON (1) / Cardin | 55 | 0.7778 | key_collision,typo_edit_distance |
| Job title | Program Manager | 161 | 5 | Program manager (32) / Programme Manager (7) / program manager (6) / Programs Manager (2)  | 48 | 0.8824 | key_collision,typo_edit_distance |
| Job title | Senior Software Engineer | 207 | 9 | Senior software engineer (29) / senior software engineer (9) / Junior Software Engineer (3 | 48 | 0.8889 | key_collision,token_reorder,typo_edit_distance |
| Job title | Project Engineer | 35 | 7 | Process Engineer (25) / Process engineer (9) / Project engineer (6) / Sr. Project Engineer | 48 | 0.8125 | key_collision,typo_edit_distance |
| What city do you work in? | Wellington | 47 | 4 | Wilmington (42) / wellington (1) / wilmington (1) / Lillington (1) | 45 | 0.8 | key_collision,typo_edit_distance |
| Job title | Software Developer | 92 | 6 | Software developer (28) / software developer (5) / Software Developer II (4) / Software-De | 40 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Administrative Assistant | 126 | 11 | Administrative assistant (21) / administrative assistant (4) / Administrative Assistant II | 39 | 0.8889 | key_collision,typo_edit_distance |
| What country do you work in? | Canada | 1638 | 5 | canada (27) / CANADA (5) / Canadá (1) / Canadw (1) / Csnada (1) | 35 | 0.8333 | key_collision,typo_edit_distance |
| What city do you work in? | New York | 786 | 5 | new york (16) / New york (14) / NEW YORK (1) / New YOrk (1) / New Yor (1) | 33 | 0.875 | key_collision,typo_edit_distance |
| What industry do you work in? | Pharmaceutical | 30 | 4 | Pharmaceuticals (29) / pharmaceuticals (2) / pharmaceutical (1) / Pharmacuticals (1) | 33 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Data Analyst | 106 | 3 | Data analyst (27) / data analyst (3) / data Analyst (1) | 31 | 1.0 | key_collision |
| Job title | Technical Writer | 43 | 7 | Technical writer (12) / Technical Editor (6) / Technical editor (4) / Technical Writer II  | 29 | 0.8125 | key_collision,typo_edit_distance |
| Job title | Team Lead | 23 | 4 | Team Leader (17) / Tech Lead (7) / Team lead (4) / Tech lead (1) | 29 | 0.7778 | key_collision,typo_edit_distance |
| What city do you work in? | St. Louis | 117 | 5 | St Louis (22) / St louis (3) / st louis (2) / St. louis (1) / St Loui (1) | 29 | 0.875 | key_collision,typo_edit_distance |
| Job title | Operations Manager | 86 | 11 | Operations manager (10) / Sr. Operations Manager (5) / operations manager (2) / Manager, O | 28 | 0.8571 | key_collision,token_reorder,typo_edit_distance |
| What country do you work in? | United States of America | 470 | 9 | United States of america (7) / United states of America (5) / United States Of America (4) | 27 | 0.9583 | key_collision,typo_edit_distance |
| Job title | Assistant Professor | 87 | 3 | Assistant professor (22) / assistant professor (4) / Asisstant Professor (1) | 27 | 0.9474 | key_collision,typo_edit_distance |
| Job title | Office Manager | 100 | 5 | Office manager (18) / office manager (5) / Office Managet (1) / Office Manger (1) / Office | 26 | 0.9286 | key_collision,typo_edit_distance |
| If you're in the U.S., what state do you work in? | North Dakota | 35 | 1 | South Dakota (25) | 25 | 0.8333 | typo_edit_distance |
| Job title | Business Analyst | 84 | 10 | Business analyst (7) / Sr Business Analyst (5) / IT Business Analyst (4) / Sr. Business An | 25 | 0.8421 | key_collision,typo_edit_distance |
| What country do you work in? | United Kingdom | 610 | 6 | United kingdom (16) / united kingdom (4) / United Kingdom. (1) / Unites kingdom (1) / Unit | 24 | 0.9286 | key_collision,typo_edit_distance |
| Job title | Executive Assistant | 188 | 4 | Executive assistant (16) / Sr. Executive Assistant (3) / Sr Executive Assistant (2) / exec | 22 | 0.8636 | key_collision,typo_edit_distance |
| Job title | Senior Editor | 34 | 6 | Senior editor (9) / Senior Auditor (7) / senior editor (3) / Senior auditor (1) / Senior E | 22 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Graphic Designer | 44 | 6 | Graphic designer (9) / graphic designer (7) / Graphic Design (3) / graphic design (1) / Sr | 22 | 0.8421 | key_collision,typo_edit_distance |
| What city do you work in? | Nashville | 116 | 2 | Asheville (18) / nashville (3) | 21 | 0.7778 | key_collision,typo_edit_distance |
| Job title | Registered Nurse | 41 | 2 | Registered nurse (16) / registered nurse (5) | 21 | 1.0 | key_collision |
| Job title | Art Director | 14 | 6 | IT Director (15) / Art director (2) / IT DIRECTOR (1) / I.T. Director (1) / art director ( | 21 | 0.8333 | key_collision,typo_edit_distance |
| What industry do you work in? | Public Library | 36 | 4 | Public library (14) / public library (5) / Public LIbrary (1) / Library--public (1) | 21 | 0.98 | key_collision,token_reorder |
| What city do you work in? | San Francisco | 574 | 5 | san francisco (9) / San francisco (7) / San Fransisco (2) / San Fransico (1) / Sam Francis | 20 | 0.8462 | key_collision,typo_edit_distance |
| Job title | Branch Manager | 15 | 7 | Brand Manager (9) / Branch manager (3) / Brand manager (3) / brand manager (2) / BRANCH MA | 20 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Data Scientist | 64 | 2 | Data scientist (16) / data scientist (3) | 19 | 1.0 | key_collision |

