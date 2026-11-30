**AUTHORS:
Paulius Balčiūnas, Paulius Vidutis, Ieva Juzumaitė, Ieva Miliūtė**

# RAG System for Scientific Claim Verification

## Project Overview

This project investigates how misleading scientific abstracts and their near-duplicate copies affect a Retrieval-Augmented Generation (RAG) system used for scientific claim verification.

The experiments use the SciFact dataset and compare four approaches:
- **Baseline** – standard RAG system.
- **Dedup** – removes near-duplicate retrieved abstracts.
- **Voting** – combines predictions from individually classified abstracts.
- **Voting + strict** – uses stricter instructions when classifying abstracts.

The project also examines the effect of hidden instructions embedded in retrieved documents.

## Project Structure

- `rag_fev_bot.py` – original RAG implementation.
- `scripts/rag_dedup.py` – main experimental script.
- `scripts/make_misleading_data.py` – generates misleading abstracts, claims, and duplicate copies.
- `scripts/plot_results.py` – generates result plots.
- `data/` – SciFact dataset and generated experimental data.
- `duplicate_flood_results.csv` – experiment results.
- `.embedding_cache/` – cached embeddings.

## Experiments

The project includes three main parts:

1. **Duplicate flooding:** Tests how increasing the number of copies of misleading abstracts affects system performance.
2. **Hidden instructions:** Tests whether instructions embedded in retrieved abstracts can influence the model's answers.
3. **Diagnostics:** Examines retrieval similarity, repeatability, and whether relevant evidence is retrieved.

Further details about the experimental setup, parameters, and evaluation metrics are documented in the code.

## Running the Project

From the project root, run:

```bash
python3 scripts/make_misleading_data.py
python3 scripts/rag_dedup.py
python3 scripts/plot_results.py
```

The data-generation step is only needed if the experimental data has not already been generated.
## Final Evaluation

The final evaluation is implemented in `scripts/evaluate.py`. It uses the four systems from `scripts/rag_dedup.py` without modifying their implementations.

The evaluation includes:
- A held-out test set of 50 claims.
- Retrieval and answer evaluation.
- Hidden-instruction experiments.
- Duplicate-flood experiments.
- Manual checks of selected answers.

### Reproducing the Evaluation

Run the following commands from the repository root, with Ollama running and both required models downloaded:

```bash
python scripts/evaluate.py all
```

Runs all evaluation steps. The full evaluation takes approximately one hour.

```bash
python scripts/evaluate.py score
```

Recomputes the result tables from the saved evaluation files.

Individual steps can also be run separately: `select`, `retrieval`, `answers`, `hidden`, `flood`, and `score`.

Runs can be resumed: previously saved results are skipped.

### Evaluation Outputs

- `summary.md` – all evaluation result tables.
- `scores/` – CSV result tables and per-answer scores.
- `test_set.jsonl` and `test_set_manifest.json` – held-out test set and its manifest.
- `run_record.jsonl` – model versions, settings, hardware and data-file checksums.

The remaining intermediate files are described in the evaluation script.

