# Consistency report  (2026-12-15 16:07)

- Rows x columns: **27940 x 18**; targets (untouched): ["What is your annual salary? (You'll indicate the currency in a later question. If you are part-time or hourly, please enter an annualized equivalent -- what you would earn if you worked the job 40 hours a week, 52 weeks a year.)"]
- Profiling: **provided by caller**
- Embeddings: **majentik/harrier-oss-v1-0.6b-MLX-4bit: 0 new texts embedded, 1331 served from cache**
- Cells changed: **17759** across 8 columns; 9045 audit rows; 0 merges waiting for review

## What was done to each column

| column | kind | normalize | coerce | resolve_entities | use_embeddings | n_unique | cells_changed | reason |
|---|---|---|---|---|---|---|---|---|
| Timestamp | datetime_string | True | datetime | False | False | 25158.0 | 0 | values parse as dates stored as text |
| How old are you? | numeric_string | True | numeric | False | False | 7.0 | 0 | semantic profile (representation=numeric, scale=nominal, role=feature): numbers stored as  |
| What industry do you work in? | categorical | True |  | True | True | 1209.0 | 620 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 1209 di |
| Job title | name_like | True |  | True | False | 13352.0 | 6995 | 13352 distinct short strings - lexical-first entity resolution; embeddings skipped (11949  |
| If your job title needs additional context, please clarify here: | identifier | True |  | False | False | 6971.0 | 1409 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 96% of  |
| How much additional monetary compensation do you get, if any (for example, bonuses or over | numeric | False |  | False | False |  | 0 | native numeric dtype - untouched |
| Please indicate the currency | categorical | True |  | True | True | 11.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 11 dist |
| If "Other," please indicate the currency here:  | identifier | True |  | False | False | 113.0 | 17 | semantic profile (representation=categorical_string, scale=nominal, role=feature): high-ca |
| If your income needs additional context, please provide it here: | identifier | True |  | False | False | 2970.0 | 632 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 98% of  |
| What country do you work in? | categorical | True |  | True | True | 368.0 | 3800 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 368 dis |
| If you're in the U.S., what state do you work in? | categorical | True |  | True | True | 131.0 | 171 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 131 dis |
| What city do you work in? | name_like | True |  | True | False | 4797.0 | 4115 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 4797 di |
| How many years of professional work experience do you have overall? | numeric_string | True | numeric | False | False | 8.0 | 0 | semantic profile (representation=numeric_string, scale=interval, role=feature): numbers st |
| How many years of professional work experience do you have in your field? | numeric_string | True | numeric | False | False | 8.0 | 0 | semantic profile (representation=numeric_string, scale=interval, role=feature): numbers st |
| What is your highest level of education completed? | categorical | True |  | True | True | 6.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 6 disti |
| What is your gender? | categorical | True |  | True | True | 5.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 5 disti |
| What is your race? (Choose all that apply.) | categorical | True |  | True | True | 48.0 | 0 | semantic profile (representation=categorical_string, scale=nominal, role=feature): 48 dist |

## Needs your decision

- `Job title` - **merges_need_review**: 3 possible merges were NOT applied automatically (see review queue).
- `What city do you work in?` - **merges_need_review**: 30 possible merges were NOT applied automatically (see review queue).
- `What country do you work in?` - **merges_need_review**: 11 possible merges were NOT applied automatically (see review queue).
- `What industry do you work in?` - **merges_need_review**: 52 possible merges were NOT applied automatically (see review queue).
- `What is your gender?` - **merges_need_review**: 1 possible merges were NOT applied automatically (see review queue).

## Warnings

- `How many years of professional work experience do you have in your field?` - **dtype_coercion_rejected**: only 0% of values parse as numbers (need 80%)
- `How many years of professional work experience do you have overall?` - **dtype_coercion_rejected**: only 0% of values parse as numbers (need 80%)
- `How old are you?` - **dtype_coercion_rejected**: only 0% of values parse as numbers (need 80%)
- `If you're in the U.S., what state do you work in?` - **narrative_text_in_categorical**: 3 long free-text values inside a categorical column were excluded from merging.
- `Job title` - **narrative_text_in_categorical**: 32 long free-text values inside a categorical column were excluded from merging.
- `What city do you work in?` - **narrative_text_in_categorical**: 55 long free-text values inside a categorical column were excluded from merging.
- `What country do you work in?` - **narrative_text_in_categorical**: 11 long free-text values inside a categorical column were excluded from merging.
- `What country do you work in?` - **possible_off_topic_values**: 6 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).
- `What industry do you work in?` - **narrative_text_in_categorical**: 18 long free-text values inside a categorical column were excluded from merging.
- `What industry do you work in?` - **possible_off_topic_values**: 1 rare values are semantically far from the rest of the column (possible wrong-column or junk entries).
- `What is your race? (Choose all that apply.)` - **narrative_text_in_categorical**: 36 long free-text values inside a categorical column were excluded from merging.

## Observations

- **llm_review**: LLM reviewed 97 queued merges: {'keep_separate': 88, 'merge': 9}.
- `If "Other," please indicate the currency here: ` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=feature): high-cardinality text
- `If "Other," please indicate the currency here: ` - **missing_tokens_nulled**: 4 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `If you're in the U.S., what state do you work in?` - **entity_resolution**: 128 -> 126 distinct values; 171 rows (0.7%) rewritten.
- `If you're in the U.S., what state do you work in?` - **similar_values_kept_separate**: 9 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `If you're in the U.S., what state do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `If your income needs additional context, please provide it here:` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=feature): 98% of rows are distinct
- `If your income needs additional context, please provide it here:` - **missing_tokens_nulled**: 5 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `If your job title needs additional context, please clarify here:` - **identifier_left_alone**: semantic profile (representation=categorical_string, scale=nominal, role=feature): 96% of rows are distinct
- `If your job title needs additional context, please clarify here:` - **missing_tokens_nulled**: 14 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `Job title` - **missing_tokens_nulled**: 4 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `Job title` - **entity_resolution**: 13319 -> 10871 distinct values; 4280 rows (15.3%) rewritten.
- `Please indicate the currency` - **similar_values_kept_separate**: 1 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `Please indicate the currency` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `Timestamp` - **dates_stored_as_text**: Dates stored as text (parsed when the profile asks for it or Normalizer(normalize_dates=True)).
- `What city do you work in?` - **missing_tokens_nulled**: 51 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `What city do you work in?` - **entity_resolution**: 4147 -> 3442 distinct values; 1484 rows (5.3%) rewritten.
- `What country do you work in?` - **missing_tokens_nulled**: 1 placeholder tokens (e.g. 'N/A', '-') converted to real nulls.
- `What country do you work in?` - **entity_resolution**: 295 -> 175 distinct values; 2171 rows (7.8%) rewritten.
- `What country do you work in?` - **similar_values_kept_separate**: 9 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What country do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `What industry do you work in?` - **entity_resolution**: 1104 -> 882 distinct values; 365 rows (1.3%) rewritten.
- `What industry do you work in?` - **similar_values_kept_separate**: 155 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What industry do you work in?` - **semantic_groups**: Distinct values that sit close together in meaning (NOT merged; useful for grouping / hierarchical encoding).
- `What is your gender?` - **similar_values_kept_separate**: 1 similar-looking value pairs were deliberately NOT merged (frequent categories, close siblings, or non-typo spellings).
- `What is your highest level of education completed?` - **closed_vocabulary**: 6 values, each >= 1% of rows: treated as real categories, only case/spacing/punctuation variants merged.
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
| Job title | Senior Software Engineer | 207 | 9 | Senior software engineer (29) / senior software engineer (9) / Junior Software Engineer (3 | 48 | 0.8889 | key_collision,token_reorder,typo_edit_distance |
| Job title | Program Manager | 161 | 5 | Program manager (32) / Programme Manager (7) / program manager (6) / Programs Manager (2)  | 48 | 0.8824 | key_collision,typo_edit_distance |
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
| Job title | Assistant Professor | 87 | 3 | Assistant professor (22) / assistant professor (4) / Asisstant Professor (1) | 27 | 0.9474 | key_collision,typo_edit_distance |
| What country do you work in? | United States of America | 470 | 9 | United States of america (7) / United states of America (5) / United States Of America (4) | 27 | 0.9583 | key_collision,typo_edit_distance |
| Job title | Office Manager | 100 | 5 | Office manager (18) / office manager (5) / Office Managet (1) / Office Manger (1) / Office | 26 | 0.9286 | key_collision,typo_edit_distance |
| Job title | Business Analyst | 84 | 10 | Business analyst (7) / Sr Business Analyst (5) / IT Business Analyst (4) / Sr. Business An | 25 | 0.8421 | key_collision,typo_edit_distance |
| If you're in the U.S., what state do you work in? | North Dakota | 35 | 1 | South Dakota (25) | 25 | 0.8333 | typo_edit_distance |
| What country do you work in? | United Kingdom | 610 | 6 | United kingdom (16) / united kingdom (4) / United Kingdom. (1) / Unites kingdom (1) / Unit | 24 | 0.9286 | key_collision,typo_edit_distance |
| Job title | Executive Assistant | 188 | 4 | Executive assistant (16) / Sr. Executive Assistant (3) / Sr Executive Assistant (2) / exec | 22 | 0.8636 | key_collision,typo_edit_distance |
| Job title | Graphic Designer | 44 | 6 | Graphic designer (9) / graphic designer (7) / Graphic Design (3) / graphic design (1) / Sr | 22 | 0.8421 | key_collision,typo_edit_distance |
| Job title | Senior Editor | 34 | 6 | Senior editor (9) / Senior Auditor (7) / senior editor (3) / Senior auditor (1) / Senior E | 22 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Registered Nurse | 41 | 2 | Registered nurse (16) / registered nurse (5) | 21 | 1.0 | key_collision |
| What city do you work in? | Nashville | 116 | 2 | Asheville (18) / nashville (3) | 21 | 0.7778 | key_collision,typo_edit_distance |
| Job title | Art Director | 14 | 6 | IT Director (15) / Art director (2) / IT DIRECTOR (1) / I.T. Director (1) / art director ( | 21 | 0.8333 | key_collision,typo_edit_distance |
| What industry do you work in? | Public Library | 36 | 4 | Public library (14) / public library (5) / Public LIbrary (1) / Library--public (1) | 21 | 0.98 | key_collision,token_reorder |
| What city do you work in? | San Francisco | 574 | 5 | san francisco (9) / San francisco (7) / San Fransisco (2) / San Fransico (1) / Sam Francis | 20 | 0.8462 | key_collision,typo_edit_distance |
| Job title | Branch Manager | 15 | 7 | Brand Manager (9) / Branch manager (3) / Brand manager (3) / brand manager (2) / BRANCH MA | 20 | 0.8571 | key_collision,typo_edit_distance |
| Job title | Associate Attorney | 66 | 4 | Associate attorney (14) / associate attorney (3) / Associate (Attorney) (1) / Associate At | 19 | 0.9444 | key_collision,typo_edit_distance |

