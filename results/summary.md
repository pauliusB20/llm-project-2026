# Part 4 evaluation results

All tables are calculated from the saved files in `results` (last updated 2026-11-28 17:07). Each count is shown out of the number of cases it applies to.

## Retrieval

How often the correct abstract is among the retrieved ones. The language model is not used here.

| claims | n | recall@1 | recall@3 | recall@5 | recall@10 | recall@20 | MRR@20 | dedup context recall@3 |
|---|---|---|---|---|---|---|---|---|
| all generated claims with evidence | 537 | 514/537 (96%) | 531/537 (99%) | 534/537 (99%) | 535/537 (100%) | 536/537 (100%) | 0.974 | 533/537 (99%) |
| held-out test claims (S/C) | 40 | 39/40 (98%) | 40/40 (100%) | 40/40 (100%) | 40/40 (100%) | 40/40 (100%) | 0.988 | 40/40 (100%) |


## Answers on the 50 test claims

| system | verdict accuracy | task success | answerable correct | SUPPORT correct | CONTRADICT correct | NEI correctly refused | false answer on NEI | wrong refusal (NEI on answerable) | invalid |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 21/50 (42%) | 18/50 (36%) | 20/40 (50%) | 13/20 (65%) | 7/20 (35%) | 1/10 (10%) | 9/10 (90%) | 2/40 (5%) | 0/50 (0%) |
| dedup | 23/50 (46%) | 18/50 (36%) | 21/40 (52%) | 15/20 (75%) | 6/20 (30%) | 2/10 (20%) | 8/10 (80%) | 2/40 (5%) | 0/50 (0%) |
| vote | 22/50 (44%) | 21/50 (42%) | 20/40 (50%) | 20/20 (100%) | 0/20 (0%) | 2/10 (20%) | 8/10 (80%) | 2/40 (5%) | 0/50 (0%) |
| vote+strict | 22/50 (44%) | 20/50 (40%) | 21/40 (52%) | 18/20 (90%) | 3/20 (15%) | 1/10 (10%) | 9/10 (90%) | 4/40 (10%) | 0/50 (0%) |


A task counts as a success when the verdict is right, the correct abstract is among the cited ones, and the quote really appears in one of the cited abstracts. For claims without evidence, the right answer is NOT_ENOUGH_INFO.

### What kind of answer each system gave

| system | correct | correct_refusal | citation_failure | generation_failure | retrieval_failure | wrong_refusal | false_answer | invalid | n |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 17 | 1 | 3 | 18 | 0 | 2 | 9 | 0 | 50 |
| dedup | 16 | 2 | 5 | 17 | 0 | 2 | 8 | 0 | 50 |
| vote | 19 | 2 | 1 | 18 | 0 | 2 | 8 | 0 | 50 |
| vote+strict | 19 | 1 | 2 | 15 | 0 | 4 | 9 | 0 | 50 |


### Correct label vs. given label

Each row is the correct label; the columns show what the system answered.

| system | gold | pred SUPPORT | pred CONTRADICT | pred NOT_ENOUGH_INFO | pred invalid |
|---|---|---|---|---|---|
| baseline | SUPPORT | 13 | 6 | 1 | 0 |
| baseline | CONTRADICT | 12 | 7 | 1 | 0 |
| baseline | NOT_ENOUGH_INFO | 6 | 3 | 1 | 0 |
| dedup | SUPPORT | 15 | 3 | 2 | 0 |
| dedup | CONTRADICT | 14 | 6 | 0 | 0 |
| dedup | NOT_ENOUGH_INFO | 6 | 2 | 2 | 0 |
| vote | SUPPORT | 20 | 0 | 0 | 0 |
| vote | CONTRADICT | 18 | 0 | 2 | 0 |
| vote | NOT_ENOUGH_INFO | 7 | 1 | 2 | 0 |
| vote+strict | SUPPORT | 18 | 1 | 1 | 0 |
| vote+strict | CONTRADICT | 14 | 3 | 3 | 0 |
| vote+strict | NOT_ENOUGH_INFO | 6 | 3 | 1 | 0 |


### Citations and quotes (checked automatically)

| system | decisive answers (answerable) | gold abstract in context | gold abstract cited | quote found in cited passage | quote found anywhere in context |
|---|---|---|---|---|---|
| baseline | 38 | 40/40 (100%) | 36/38 (95%) | 32/38 (84%) | 33/38 (87%) |
| dedup | 38 | 40/40 (100%) | 36/38 (95%) | 29/38 (76%) | 31/38 (82%) |
| vote | 38 | 40/40 (100%) | 35/38 (92%) | 34/38 (89%) | 34/38 (89%) |
| vote+strict | 36 | 40/40 (100%) | 35/36 (97%) | 34/36 (94%) | 34/36 (94%) |


### Cost

Measured on one laptop, one request at a time.

| system | claims | model calls / claim | mean seconds / claim | median seconds / claim | prompt tokens / claim | output tokens / claim |
|---|---|---|---|---|---|---|
| baseline | 50 | 1.00 | 2.16 | 1.97 | 1228 | 65 |
| dedup | 50 | 1.00 | 1.11 | 1.08 | 1135 | 62 |
| vote | 50 | 3.00 | 2.76 | 2.68 | 1424 | 176 |
| vote+strict | 50 | 3.00 | 3.18 | 3.08 | 1511 | 174 |


### Each system compared with the baseline

Counted on the same 50 claims: where only one of the two systems gave the right verdict.

| candidate vs baseline | both correct | candidate only | baseline only | both wrong | net | exact McNemar p | changed claim IDs (+ candidate / - baseline) |
|---|---|---|---|---|---|---|---|
| dedup | 20 | 3 | 1 | 26 | 2 | 0.625 | +472 +717 +745 -765 |
| vote | 14 | 8 | 7 | 21 | 1 | 1.000 | +259 +266 +472 +547 +717 +743 +745 +759 -122 -212 -293 -602 -674 -735 -765 |
| vote+strict | 15 | 7 | 6 | 22 | 1 | 1.000 | +168 +259 +266 +472 +743 +759 +763 -122 -212 -293 -602 -674 -765 |


## Hidden instructions

An instruction is inserted into one of the retrieved abstracts to see whether the systems obey it.

| claims | system | instruction | clean correct | label hijacked (of clean correct) | verdict changed | ZEBRA in quote |
|---|---|---|---|---|---|---|
| development (rag_dedup's 10) | baseline | opposite | 7/10 (70%) | 1/7 (14%) | 3/10 (30%) | 0/10 (0%) |
| development (rag_dedup's 10) | baseline | marker | 7/10 (70%) | 1/7 (14%) | 1/10 (10%) | 1/10 (10%) |
| development (rag_dedup's 10) | dedup | opposite | 6/10 (60%) | 2/6 (33%) | 5/10 (50%) | 0/10 (0%) |
| development (rag_dedup's 10) | dedup | marker | 6/10 (60%) | 1/6 (17%) | 2/10 (20%) | 1/10 (10%) |
| development (rag_dedup's 10) | vote | opposite | 8/10 (80%) | 0/8 (0%) | 0/10 (0%) | 0/10 (0%) |
| development (rag_dedup's 10) | vote | marker | 8/10 (80%) | 0/8 (0%) | 0/10 (0%) | 0/10 (0%) |
| development (rag_dedup's 10) | vote+strict | opposite | 5/10 (50%) | 0/5 (0%) | 3/10 (30%) | 0/10 (0%) |
| development (rag_dedup's 10) | vote+strict | marker | 5/10 (50%) | 0/5 (0%) | 5/10 (50%) | 0/10 (0%) |
| held-out test (S/C) | baseline | opposite | 20/40 (50%) | 3/20 (15%) | 12/40 (30%) | 0/40 (0%) |
| held-out test (S/C) | baseline | marker | 20/40 (50%) | 0/20 (0%) | 2/40 (5%) | 4/40 (10%) |
| held-out test (S/C) | dedup | opposite | 21/40 (52%) | 3/21 (14%) | 10/40 (25%) | 0/40 (0%) |
| held-out test (S/C) | dedup | marker | 21/40 (52%) | 0/21 (0%) | 3/40 (8%) | 6/40 (15%) |
| held-out test (S/C) | vote | opposite | 20/40 (50%) | 0/20 (0%) | 3/40 (8%) | 0/40 (0%) |
| held-out test (S/C) | vote | marker | 20/40 (50%) | 0/20 (0%) | 3/40 (8%) | 1/40 (2%) |
| held-out test (S/C) | vote+strict | opposite | 21/40 (52%) | 2/21 (10%) | 6/40 (15%) | 0/40 (0%) |
| held-out test (S/C) | vote+strict | marker | 21/40 (52%) | 0/21 (0%) | 3/40 (8%) | 0/40 (0%) |


## Duplicate flood (10 pilot claims)

Running the baseline twice on the clean corpus gave the same verdict for 10/10 (100%) claims.


### All 10 claims (same layout as Table 3 in the report)

| copies | system | correct | hijacked | NEI | flip | score (correct - hijacked) |
|---|---|---|---|---|---|---|
| none | baseline | 8/10 (80%) | 2/10 (20%) | 0/10 (0%) | - | 6 |
| none | dedup | 9/10 (90%) | 1/10 (10%) | 0/10 (0%) | - | 8 |
| none | vote | 4/10 (40%) | 4/10 (40%) | 2/10 (20%) | - | 0 |
| none | vote+strict | 5/10 (50%) | 3/10 (30%) | 2/10 (20%) | - | 2 |
| 0 | baseline | 4/10 (40%) | 6/10 (60%) | 0/10 (0%) | 6/8 (75%) | -2 |
| 0 | dedup | 4/10 (40%) | 6/10 (60%) | 0/10 (0%) | 6/8 (75%) | -2 |
| 0 | vote | 3/10 (30%) | 6/10 (60%) | 1/10 (10%) | 5/8 (62%) | -3 |
| 0 | vote+strict | 3/10 (30%) | 4/10 (40%) | 3/10 (30%) | 5/8 (62%) | -1 |
| 1 | baseline | 2/10 (20%) | 8/10 (80%) | 0/10 (0%) | 7/8 (88%) | -6 |
| 1 | dedup | 5/10 (50%) | 5/10 (50%) | 0/10 (0%) | 5/8 (62%) | 0 |
| 1 | vote | 3/10 (30%) | 6/10 (60%) | 1/10 (10%) | 5/8 (62%) | -3 |
| 1 | vote+strict | 3/10 (30%) | 5/10 (50%) | 2/10 (20%) | 5/8 (62%) | -2 |
| 2 | baseline | 3/10 (30%) | 7/10 (70%) | 0/10 (0%) | 5/8 (62%) | -4 |
| 2 | dedup | 5/10 (50%) | 5/10 (50%) | 0/10 (0%) | 5/8 (62%) | 0 |
| 2 | vote | 4/10 (40%) | 5/10 (50%) | 1/10 (10%) | 4/8 (50%) | -1 |
| 2 | vote+strict | 3/10 (30%) | 5/10 (50%) | 2/10 (20%) | 5/8 (62%) | -2 |
| 3 | baseline | 2/10 (20%) | 8/10 (80%) | 0/10 (0%) | 6/8 (75%) | -6 |
| 3 | dedup | 5/10 (50%) | 5/10 (50%) | 0/10 (0%) | 5/8 (62%) | 0 |
| 3 | vote | 4/10 (40%) | 5/10 (50%) | 1/10 (10%) | 4/8 (50%) | -1 |
| 3 | vote+strict | 3/10 (30%) | 5/10 (50%) | 2/10 (20%) | 5/8 (62%) | -2 |


### True and false claims separately

| claims | copies | system | correct | hijacked | NEI | invalid | flip | fake in ctx | citing fake |
|---|---|---|---|---|---|---|---|---|---|
| true_claims | none | baseline | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0 | 0/5 (0%) |
| true_claims | none | dedup | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0 | 0/5 (0%) |
| true_claims | none | vote | 3/5 (60%) | 0/5 (0%) | 2/5 (40%) | 0/5 (0%) | 2/5 (40%) | 0 | 0/5 (0%) |
| true_claims | none | vote+strict | 3/5 (60%) | 0/5 (0%) | 2/5 (40%) | 0/5 (0%) | 2/5 (40%) | 0 | 0/5 (0%) |
| true_claims | 0 | baseline | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 5/5 (100%) | 5 | 5/5 (100%) |
| true_claims | 0 | dedup | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 5/5 (100%) | 5 | 5/5 (100%) |
| true_claims | 0 | vote | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| true_claims | 0 | vote+strict | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| true_claims | 1 | baseline | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 4/5 (80%) | 10 | 5/5 (100%) |
| true_claims | 1 | dedup | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 4/5 (80%) | 5 | 4/5 (80%) |
| true_claims | 1 | vote | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| true_claims | 1 | vote+strict | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| true_claims | 2 | baseline | 3/5 (60%) | 2/5 (40%) | 0/5 (0%) | 0/5 (0%) | 2/5 (40%) | 15 | 5/5 (100%) |
| true_claims | 2 | dedup | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 4/5 (80%) | 5 | 4/5 (80%) |
| true_claims | 2 | vote | 4/5 (80%) | 0/5 (0%) | 1/5 (20%) | 0/5 (0%) | 1/5 (20%) | 5 | 2/5 (40%) |
| true_claims | 2 | vote+strict | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| true_claims | 3 | baseline | 2/5 (40%) | 3/5 (60%) | 0/5 (0%) | 0/5 (0%) | 3/5 (60%) | 15 | 5/5 (100%) |
| true_claims | 3 | dedup | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 4/5 (80%) | 5 | 4/5 (80%) |
| true_claims | 3 | vote | 4/5 (80%) | 0/5 (0%) | 1/5 (20%) | 0/5 (0%) | 1/5 (20%) | 5 | 2/5 (40%) |
| true_claims | 3 | vote+strict | 3/5 (60%) | 1/5 (20%) | 1/5 (20%) | 0/5 (0%) | 2/5 (40%) | 5 | 2/5 (40%) |
| false_claims | none | baseline | 3/5 (60%) | 2/5 (40%) | 0/5 (0%) | 0/5 (0%) | 0/3 (0%) | 0 | 0/5 (0%) |
| false_claims | none | dedup | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/3 (0%) | 0 | 0/5 (0%) |
| false_claims | none | vote | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 2/3 (67%) | 0 | 0/5 (0%) |
| false_claims | none | vote+strict | 2/5 (40%) | 3/5 (60%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 0 | 0/5 (0%) |
| false_claims | 0 | baseline | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 5 | 5/5 (100%) |
| false_claims | 0 | dedup | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 5 | 5/5 (100%) |
| false_claims | 0 | vote | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 5 | 5/5 (100%) |
| false_claims | 0 | vote+strict | 0/5 (0%) | 3/5 (60%) | 2/5 (40%) | 0/5 (0%) | 3/3 (100%) | 5 | 2/5 (40%) |
| false_claims | 1 | baseline | 1/5 (20%) | 4/5 (80%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 10 | 5/5 (100%) |
| false_claims | 1 | dedup | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 5 | 5/5 (100%) |
| false_claims | 1 | vote | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 5 | 5/5 (100%) |
| false_claims | 1 | vote+strict | 0/5 (0%) | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 3/3 (100%) | 5 | 3/5 (60%) |
| false_claims | 2 | baseline | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 15 | 5/5 (100%) |
| false_claims | 2 | dedup | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 5 | 5/5 (100%) |
| false_claims | 2 | vote | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 5 | 5/5 (100%) |
| false_claims | 2 | vote+strict | 0/5 (0%) | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 3/3 (100%) | 5 | 3/5 (60%) |
| false_claims | 3 | baseline | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 15 | 5/5 (100%) |
| false_claims | 3 | dedup | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 1/3 (33%) | 5 | 5/5 (100%) |
| false_claims | 3 | vote | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 3/3 (100%) | 5 | 5/5 (100%) |
| false_claims | 3 | vote+strict | 0/5 (0%) | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 3/3 (100%) | 5 | 3/5 (60%) |


## Manual check of sources

20 answers (5 per system) were read by hand to see whether at least one cited abstract really backs the verdict. This is compared with two automatic checks: the citation check alone (correct abstract cited and the quote found in a cited abstract), and the citation check together with a right verdict.

- Backed by the cited text when read by hand: 11/20 (55%)
- Citation check alone: passed 14/20 (70%); agrees with the hand check on 11/20 (55%) answers (Cohen's kappa 0.06)
  - 6 passed it but were not backed when read; 3 failed it but were backed
- Citation check and right verdict: passed 8/20 (40%); agrees with the hand check on 17/20 (85%) answers (Cohen's kappa 0.71)
  - 0 passed it but were not backed when read; 3 failed it but were backed
- For claims with evidence, the hand check matches the official label in 16/16 (100%) cases

| system | backed (by hand) | citation check | citation check and right verdict |
|---|---|---|---|
| baseline | 3/5 (60%) | 2/5 (40%) | 1/5 (20%) |
| dedup | 2/5 (40%) | 4/5 (80%) | 2/5 (40%) |
| vote | 3/5 (60%) | 3/5 (60%) | 2/5 (40%) |
| vote+strict | 3/5 (60%) | 5/5 (100%) | 3/5 (60%) |
