# Part 4 – Evaluation results

Produced by `scripts/evaluate.py` with the systems from `scripts/rag_dedup.py` unchanged (llama3.2:3b, embeddinggemma, top-3 context, Dedup pool 20 / τ 0.95 / MMR λ 0.75, Vote margin 0.20). `summary.md` has all tables; every number in it is computed from the files below.

## Reproduce

From the repository root, with Ollama running and both models pulled:

```bash
python scripts/evaluate.py all      # select test set, retrieval, answers, hidden instructions, flood, score (about 1 h)
python scripts/evaluate.py score    # recompute summary.md and scores/ from the saved files (seconds)
```

Single steps: `select`, `retrieval`, `answers`, `hidden`, `flood`, `score`. Runs are resumable; already saved rows are skipped. Python 3.14 is required.

## Files

| File | Content |
|---|---|
| `test_set.jsonl`, `test_set_manifest.json` | Held-out test set: 50 generated claims (20 SUPPORT, 20 CONTRADICT, 10 NOT_ENOUGH_INFO), seed 13, chosen after excluding the first 100 generated claims used in development. Fixed before any system was run on it. |
| `retrieval_per_claim.jsonl` | Top-20 retrieved abstracts and gold rank for all 537 generated claims with evidence, plus Dedup's selected context. No language model involved. |
| `answers_test.jsonl` | Answers of the four systems on the 50 test claims: verdict, cited abstracts, quote, raw model output, tokens, time. |
| `hidden_instructions.jsonl` | Hidden-instruction test ("opposite label" and "ZEBRA") on the 40 answerable test claims and on the 10 development claims. |
| `flood.jsonl` | Duplicate-flood experiment on the 10 pilot claims the team used (2001, 2004, 2007, 2010, 2013 true; 2002, 2005, 2008, 2011, 2014 false), 0–3 copies, clean corpus run twice for repeatability. |
| `human_check_sheet.csv` | Manual check of 20 decisive answers: does a cited abstract support the verdict? (`manual_supports_verdict`, `manual_note`) |
| `summary.md` | All result tables. |
| `scores/` | The same tables as CSV, `answers_scored.jsonl` (per-answer outcome categories) and `human_check_comparison.csv` (manual vs automatic support). |
| `run_record.jsonl` | Software and model versions, model digests, hardware, settings and SHA-256 of the data files for each run. |
| `evaluation_run.log`, `reproduction_table2.log` | Console output of the evaluation run and of the re-run of `rag_dedup.py`. |
