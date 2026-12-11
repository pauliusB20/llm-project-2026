# How the quote check was chosen

Chosen on the 50 development claims (`dev_set.jsonl`), not the test claims. The four systems were run once with llama3.2:3b, and three wordings of the check were applied to the saved answers. Counts are correct answers out of 200 (50 claims × 4 systems).

| Wording | Correct before | Correct after | Correct answers broken | Wrong answers fixed |
|---|---|---|---|---|
| v1: rules with word examples ("prevents" vs "causes", …) | 93/200 | 122/200 | 33 | 62 |
| **v2: short reason first, "wording may differ", no word examples** | 93/200 | **124/200** | **21** | 52 |
| v3: restate the finding first, one example | 93/200 | 119/200 | 41 | 67 |

v2 was chosen because it gave the most correct answers and broke the fewest. v1's word examples made the model answer OPPOSITE whenever such a word appeared, for example a sentence containing "causes" that stated the claim word for word (development claim 123). The final prompt is `QUOTE_CHECK_PROMPT` in `scripts/evaluate_extension.py`.
