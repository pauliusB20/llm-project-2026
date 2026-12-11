# Grounding rule (no model calls)

A SUPPORT or CONTRADICT answer whose quote is not found in the abstracts the system was given becomes NOT_ENOUGH_INFO. Applied to the saved answers; development claims first, test claims once.

| set | model | defence | system | accuracy before | accuracy with rule | NEI correct before | NEI correct with rule | NEI on answerable claims with rule |
|---|---|---|---|---|---|---|---|---|
| test | llama3.2:3b | none | baseline | 21/50 (29%-56%) | 19/50 (26%-52%) | 1/10 (2%-40%) | 2/10 (6%-51%) | 7/40 (9%-32%) |
| test | llama3.2:3b | none | dedup | 23/50 (33%-60%) | 19/50 (26%-52%) | 2/10 (6%-51%) | 3/10 (11%-60%) | 9/40 (12%-38%) |
| test | llama3.2:3b | none | vote | 22/50 (31%-58%) | 23/50 (33%-60%) | 2/10 (6%-51%) | 4/10 (17%-69%) | 6/40 (7%-29%) |
| test | llama3.2:3b | none | vote+strict | 22/50 (31%-58%) | 22/50 (31%-58%) | 1/10 (2%-40%) | 3/10 (11%-60%) | 6/40 (7%-29%) |
| test | llama3.1:8b | none | baseline | 32/50 (50%-76%) | 24/50 (35%-61%) | 1/10 (2%-40%) | 4/10 (17%-69%) | 17/40 (29%-58%) |
| test | llama3.1:8b | none | dedup | 36/50 (58%-83%) | 26/50 (39%-65%) | 1/10 (2%-40%) | 3/10 (11%-60%) | 14/40 (22%-50%) |
| test | llama3.1:8b | none | vote | 36/50 (58%-83%) | 36/50 (58%-83%) | 2/10 (6%-51%) | 4/10 (17%-69%) | 6/40 (7%-29%) |
| test | llama3.1:8b | none | vote+strict | 36/50 (58%-83%) | 38/50 (63%-86%) | 3/10 (11%-60%) | 5/10 (24%-76%) | 6/40 (7%-29%) |
| dev | llama3.2:3b | none | baseline | 24/50 (35%-61%) | 22/50 (31%-58%) | 0/10 (0%-28%) | 1/10 (2%-40%) | 5/40 (5%-26%) |
| dev | llama3.2:3b | none | dedup | 25/50 (37%-63%) | 21/50 (29%-56%) | 0/10 (0%-28%) | 1/10 (2%-40%) | 6/40 (7%-29%) |
| dev | llama3.2:3b | none | vote | 23/50 (33%-60%) | 20/50 (28%-54%) | 2/10 (6%-51%) | 2/10 (6%-51%) | 4/40 (4%-23%) |
| dev | llama3.2:3b | none | vote+strict | 21/50 (29%-56%) | 17/50 (22%-48%) | 1/10 (2%-40%) | 1/10 (2%-40%) | 12/40 (18%-45%) |
| test | llama3.2:3b | quote-check | baseline | 25/50 (37%-63%) | 24/50 (35%-61%) | 2/10 (6%-51%) | 3/10 (11%-60%) | 9/40 (12%-38%) |
| test | llama3.2:3b | quote-check | dedup | 26/50 (39%-65%) | 23/50 (33%-60%) | 2/10 (6%-51%) | 3/10 (11%-60%) | 11/40 (16%-43%) |
| test | llama3.2:3b | quote-check | vote | 34/50 (54%-79%) | 34/50 (54%-79%) | 3/10 (11%-60%) | 5/10 (24%-76%) | 6/40 (7%-29%) |
| test | llama3.2:3b | quote-check | vote+strict | 22/50 (31%-58%) | 23/50 (33%-60%) | 1/10 (2%-40%) | 3/10 (11%-60%) | 8/40 (10%-35%) |
