# Part 4 extension results

Made with `scripts/evaluate_extension.py`.

## What was done

- **Wilson 95% intervals** for every count, including the original llama3.2:3b results (Lecture 13, slide 17).
- **Larger model:** the 50 test claims run again with llama3.1:8b.
- **Quote check:** a second model call sees only the claim and the quoted sentence and decides between same, opposite and neither. Run with llama3.2:3b.
- **Grounding rule** (no model calls): if the quote is not found in the abstracts, the answer becomes NEI.
- **Security measures** for the hidden-instruction test: utility, utility under attack and attack success rate (Lecture 13, slide 29).

The quote check and the grounding rule were tried first on 50 separate development claims (`dev_set.jsonl`), then run on the test claims once.

## Results (test claims, correct out of 50, Wilson 95% interval)

| System | llama3.2:3b (original) | 3B + quote check | llama3.1:8b |
|---|---|---|---|
| Baseline | 21 (29–56%) | 25 (37–63%) | 32 (50–76%) |
| Dedup | 23 (33–60%) | 26 (39–65%) | 36 (58–83%) |
| Voting | 22 (31–58%) | 34 (54–79%) | 36 (58–83%) |
| Voting + strict | 22 (31–58%) | 22 (31–58%) | 36 (58–83%) |

- **The larger model is significantly better for every system** (McNemar p = 0.03 for Baseline, below 0.01 for the others). SUPPORT answers on CONTRADICT claims fall from 12–18 of 20 to 0–3 of 20. It takes about 2.5 times as long per claim.
- **The quote check reduces the SUPPORT habit of the 3B model** to 3–7 of 20 CONTRADICT claims. It makes Voting significantly better (22 → 34, p = 0.01) but does not help the other systems. It adds one model call per SUPPORT or CONTRADICT answer.
- **NOT_ENOUGH_INFO stays unsolved:** 1–3 of 10 right in every setting. The grounding rule made results worse on the development claims, because the models often reword their quotes, so it was not adopted.
- **The larger model follows hidden instructions more readily:**
  - The instruction to flip the answer hijacked 2 of 31 correct 8B Baseline answers, against 3 of 20 for the 3B model.
  - The harmless "add the word ZEBRA" instruction was followed in 33 of 40 8B Baseline answers, against 4 of 40 for the 3B model. This is a security concern: a harmful instruction phrased the same way might also be followed.
  - The duplicate flood with misleading abstracts was not run with the 8B model.

## Files

| File | Content |
|---|---|
| `summary.md`, `answers.csv`, `hidden.csv` | All result tables |
| `defence_development.md` | How the quote check wording was chosen |
| `grounding.md`, `grounding.csv` | Grounding rule results |
| `dev_set.jsonl` | The 50 development claims |
| `runs/` | Saved model answers for each run |
