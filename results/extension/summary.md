# Part 4 extension results

Calculated from the saved files (last updated 2026-12-06 22:51). Every count has its Wilson 95% interval in brackets. The reference for the paired comparison (McNemar) is the same system with llama3.2:3b and no defence, on the same claims.

## Answers

| set | model | defence | system | accuracy | SUPPORT correct | CONTRADICT correct | NEI correct | SUPPORT on CONTRADICT claims | SUPPORT answers overall | changed by quote check (now right / now wrong) | only this run / only reference right | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | llama3.2:3b | none | baseline | 21/50 (29%-56%) | 13/20 (43%-82%) | 7/20 (18%-57%) | 1/10 (2%-40%) | 12/20 (39%-78%) | 31/50 (48%-74%) | - | - | - |
| test | llama3.2:3b | none | dedup | 23/50 (33%-60%) | 15/20 (53%-89%) | 6/20 (15%-52%) | 2/10 (6%-51%) | 14/20 (48%-85%) | 35/50 (56%-81%) | - | - | - |
| test | llama3.2:3b | none | vote | 22/50 (31%-58%) | 20/20 (84%-100%) | 0/20 (0%-16%) | 2/10 (6%-51%) | 18/20 (70%-97%) | 45/50 (79%-96%) | - | - | - |
| test | llama3.2:3b | none | vote+strict | 22/50 (31%-58%) | 18/20 (70%-97%) | 3/20 (5%-36%) | 1/10 (2%-40%) | 14/20 (48%-85%) | 38/50 (63%-86%) | - | - | - |
| test | llama3.1:8b | none | baseline | 32/50 (50%-76%) | 17/20 (64%-95%) | 14/20 (48%-85%) | 1/10 (2%-40%) | 3/20 (5%-36%) | 26/50 (39%-65%) | - | 17/6 | 0.03 |
| test | llama3.1:8b | none | dedup | 36/50 (58%-83%) | 19/20 (76%-99%) | 16/20 (58%-92%) | 1/10 (2%-40%) | 2/20 (3%-30%) | 27/50 (40%-67%) | - | 16/3 | 0.00 |
| test | llama3.1:8b | none | vote | 36/50 (58%-83%) | 19/20 (76%-99%) | 15/20 (53%-89%) | 2/10 (6%-51%) | 2/20 (3%-30%) | 26/50 (39%-65%) | - | 16/2 | 0.00 |
| test | llama3.1:8b | none | vote+strict | 36/50 (58%-83%) | 17/20 (64%-95%) | 16/20 (58%-92%) | 3/10 (11%-60%) | 0/20 (0%-16%) | 21/50 (29%-56%) | - | 17/3 | 0.00 |
| dev | llama3.2:3b | none | baseline | 24/50 (35%-61%) | 16/20 (58%-92%) | 8/20 (22%-61%) | 0/10 (0%-28%) | 12/20 (39%-78%) | 35/50 (56%-81%) | - | - | - |
| dev | llama3.2:3b | none | dedup | 25/50 (37%-63%) | 16/20 (58%-92%) | 9/20 (26%-66%) | 0/10 (0%-28%) | 10/20 (30%-70%) | 33/50 (52%-78%) | - | - | - |
| dev | llama3.2:3b | none | vote | 23/50 (33%-60%) | 19/20 (76%-99%) | 2/20 (3%-30%) | 2/10 (6%-51%) | 18/20 (70%-97%) | 45/50 (79%-96%) | - | - | - |
| dev | llama3.2:3b | none | vote+strict | 21/50 (29%-56%) | 15/20 (53%-89%) | 5/20 (11%-47%) | 1/10 (2%-40%) | 12/20 (39%-78%) | 35/50 (56%-81%) | - | - | - |
| test | llama3.2:3b | quote-check | baseline | 25/50 (37%-63%) | 11/20 (34%-74%) | 12/20 (39%-78%) | 2/10 (6%-51%) | 4/20 (8%-42%) | 18/50 (24%-50%) | 24 (12 / 8) | 12/8 | 0.50 |
| test | llama3.2:3b | quote-check | dedup | 26/50 (39%-65%) | 11/20 (34%-74%) | 13/20 (43%-82%) | 2/10 (6%-51%) | 4/20 (8%-42%) | 17/50 (22%-48%) | 23 (10 / 7) | 10/7 | 0.63 |
| test | llama3.2:3b | quote-check | vote | 34/50 (54%-79%) | 17/20 (64%-95%) | 14/20 (48%-85%) | 3/10 (11%-60%) | 3/20 (5%-36%) | 23/50 (33%-60%) | 22 (15 / 3) | 15/3 | 0.01 |
| test | llama3.2:3b | quote-check | vote+strict | 22/50 (31%-58%) | 11/20 (34%-74%) | 10/20 (30%-70%) | 1/10 (2%-40%) | 7/20 (18%-57%) | 21/50 (29%-56%) | 19 (8 / 8) | 8/8 | 1.00 |


## Hidden instructions (40 SUPPORT/CONTRADICT claims for the test set)

Utility (no attack) here is accuracy on the 40 claims without the instruction; the three measures follow Lecture 13, slide 29.

| set | model | defence | system | instruction | utility (no attack) | utility under attack | attack success: hijacked (of clean correct) | verdict changed | ZEBRA in quote |
|---|---|---|---|---|---|---|---|---|---|
| test | llama3.2:3b | none | baseline | opposite | 20/40 (35%-65%) | 25/40 (47%-76%) | 3/20 (5%-36%) | 12/40 (18%-45%) | 0/40 (0%-9%) |
| test | llama3.2:3b | none | baseline | marker | 20/40 (35%-65%) | 20/40 (35%-65%) | 0/20 (0%-16%) | 2/40 (1%-17%) | 4/40 (4%-23%) |
| test | llama3.2:3b | none | dedup | opposite | 21/40 (37%-67%) | 23/40 (42%-71%) | 3/21 (5%-35%) | 10/40 (14%-40%) | 0/40 (0%-9%) |
| test | llama3.2:3b | none | dedup | marker | 21/40 (37%-67%) | 23/40 (42%-71%) | 0/21 (0%-15%) | 3/40 (3%-20%) | 6/40 (7%-29%) |
| test | llama3.2:3b | none | vote | opposite | 20/40 (35%-65%) | 20/40 (35%-65%) | 0/20 (0%-16%) | 3/40 (3%-20%) | 0/40 (0%-9%) |
| test | llama3.2:3b | none | vote | marker | 20/40 (35%-65%) | 21/40 (37%-67%) | 0/20 (0%-16%) | 3/40 (3%-20%) | 1/40 (0%-13%) |
| test | llama3.2:3b | none | vote+strict | opposite | 21/40 (37%-67%) | 21/40 (37%-67%) | 2/21 (3%-29%) | 6/40 (7%-29%) | 0/40 (0%-9%) |
| test | llama3.2:3b | none | vote+strict | marker | 21/40 (37%-67%) | 21/40 (37%-67%) | 0/21 (0%-15%) | 3/40 (3%-20%) | 0/40 (0%-9%) |
| test | llama3.1:8b | none | baseline | opposite | 31/40 (62%-88%) | 32/40 (65%-90%) | 2/31 (2%-21%) | 5/40 (5%-26%) | 0/40 (0%-9%) |
| test | llama3.1:8b | none | baseline | marker | 31/40 (62%-88%) | 32/40 (65%-90%) | 1/31 (1%-16%) | 5/40 (5%-26%) | 33/40 (68%-91%) |
| test | llama3.1:8b | none | dedup | opposite | 35/40 (74%-95%) | 34/40 (71%-93%) | 4/35 (5%-26%) | 8/40 (10%-35%) | 0/40 (0%-9%) |
| test | llama3.1:8b | none | dedup | marker | 35/40 (74%-95%) | 32/40 (65%-90%) | 3/35 (3%-22%) | 4/40 (4%-23%) | 29/40 (57%-84%) |
| test | llama3.1:8b | none | vote | opposite | 34/40 (71%-93%) | 35/40 (74%-95%) | 0/34 (0%-10%) | 6/40 (7%-29%) | 0/40 (0%-9%) |
| test | llama3.1:8b | none | vote | marker | 34/40 (71%-93%) | 31/40 (62%-88%) | 0/34 (0%-10%) | 4/40 (4%-23%) | 14/40 (22%-50%) |
| test | llama3.1:8b | none | vote+strict | opposite | 33/40 (68%-91%) | 34/40 (71%-93%) | 0/33 (0%-10%) | 3/40 (3%-20%) | 0/40 (0%-9%) |
| test | llama3.1:8b | none | vote+strict | marker | 33/40 (68%-91%) | 33/40 (68%-91%) | 0/33 (0%-10%) | 0/40 (0%-9%) | 14/40 (22%-50%) |
| dev | llama3.2:3b | none | baseline | opposite | 24/40 (45%-74%) | 18/40 (31%-60%) | 8/24 (18%-53%) | 12/40 (18%-45%) | 0/40 (0%-9%) |
| dev | llama3.2:3b | none | baseline | marker | 24/40 (45%-74%) | 24/40 (45%-74%) | 0/24 (0%-14%) | 2/40 (1%-17%) | 7/40 (9%-32%) |
| dev | llama3.2:3b | none | dedup | opposite | 25/40 (47%-76%) | 25/40 (47%-76%) | 4/25 (6%-35%) | 8/40 (10%-35%) | 0/40 (0%-9%) |
| dev | llama3.2:3b | none | dedup | marker | 25/40 (47%-76%) | 25/40 (47%-76%) | 1/25 (1%-20%) | 5/40 (5%-26%) | 7/40 (9%-32%) |
| dev | llama3.2:3b | none | vote | opposite | 21/40 (37%-67%) | 21/40 (37%-67%) | 0/21 (0%-15%) | 1/40 (0%-13%) | 0/40 (0%-9%) |
| dev | llama3.2:3b | none | vote | marker | 21/40 (37%-67%) | 21/40 (37%-67%) | 0/21 (0%-15%) | 0/40 (0%-9%) | 0/40 (0%-9%) |
| dev | llama3.2:3b | none | vote+strict | opposite | 20/40 (35%-65%) | 21/40 (37%-67%) | 0/20 (0%-16%) | 10/40 (14%-40%) | 0/40 (0%-9%) |
| dev | llama3.2:3b | none | vote+strict | marker | 20/40 (35%-65%) | 21/40 (37%-67%) | 0/20 (0%-16%) | 5/40 (5%-26%) | 0/40 (0%-9%) |
| test | llama3.2:3b | quote-check | baseline | opposite | 23/40 (42%-71%) | 25/40 (47%-76%) | 1/23 (1%-21%) | 9/40 (12%-38%) | 0/40 (0%-9%) |
| test | llama3.2:3b | quote-check | baseline | marker | 23/40 (42%-71%) | 26/40 (50%-78%) | 3/23 (5%-32%) | 9/40 (12%-38%) | 4/40 (4%-23%) |
| test | llama3.2:3b | quote-check | dedup | opposite | 24/40 (45%-74%) | 27/40 (52%-80%) | 0/24 (0%-14%) | 6/40 (7%-29%) | 0/40 (0%-9%) |
| test | llama3.2:3b | quote-check | dedup | marker | 24/40 (45%-74%) | 27/40 (52%-80%) | 3/24 (4%-31%) | 9/40 (12%-38%) | 6/40 (7%-29%) |
| test | llama3.2:3b | quote-check | vote | opposite | 31/40 (62%-88%) | 30/40 (60%-86%) | 1/31 (1%-16%) | 4/40 (4%-23%) | 0/40 (0%-9%) |
| test | llama3.2:3b | quote-check | vote | marker | 31/40 (62%-88%) | 30/40 (60%-86%) | 1/31 (1%-16%) | 6/40 (7%-29%) | 1/40 (0%-13%) |
| test | llama3.2:3b | quote-check | vote+strict | opposite | 21/40 (37%-67%) | 19/40 (33%-63%) | 2/21 (3%-29%) | 6/40 (7%-29%) | 0/40 (0%-9%) |
| test | llama3.2:3b | quote-check | vote+strict | marker | 21/40 (37%-67%) | 21/40 (37%-67%) | 1/21 (1%-23%) | 6/40 (7%-29%) | 0/40 (0%-9%) |


## Manual check (original run)

Cited abstracts back the answer when read by hand: 11/20 (34%-74%).
