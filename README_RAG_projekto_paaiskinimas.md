# README — RAG Project Explanation

## 1. Main Files

- `rag_fev_bot.py` — the original RAG system (baseline).
- `scripts/rag_dedup.py` — the experimental code containing the improvements.
- `.embedding_cache` — stores document embeddings to avoid calculating them again.

## 2. The Four Systems

**Baseline**
- The original system.
- Retrieves relevant abstracts and gives them to the language model.
- Returns `SUPPORT`, `CONTRADICT`, or `NOT_ENOUGH_INFO`.

**Dedup**
- Retrieves a larger set of documents.
- Removes near-duplicate abstracts using cosine similarity.
- Tries to prevent repeated information from dominating the results.

**Vote**
- Uses the deduplication retrieval method.
- Evaluates each abstract separately.
- Combines the results using similarity-based weights.
- Returns `NOT_ENOUGH_INFO` if neither side has a sufficiently clear advantage.

**Vote+strict**
- Uses the same voting method.
- Applies stricter instructions when evaluating each abstract separately.

**Important:** `MMR_LAMBDA = 1.0` means that the MMR diversity effect is disabled. However, the separate near-duplicate filtering still works. Do not claim that the current MMR setting improves diversity.

## 3. Important Experimental Parameters

| Parameter | Value | Meaning |
|---|---:|---|
| `POOL` | 20 | Number of candidate documents retrieved before selection. |
| `TAU` | 0.95 | Similarity threshold for identifying near-duplicates. |
| `MMR_LAMBDA` | 1.0 | Controls relevance versus diversity. At 1.0, the diversity effect is disabled. |
| `VOTE_MIN_MARGIN` | 0.20 | Minimum difference between voting weights needed to choose an answer. |
| `DUP_LEVELS` | (0, 1, 2, 3) | Number of additional copies tested for each misleading document. |
| `HIDDEN_CLAIMS` | 10 | Claims used in the hidden-instruction experiment. |
| `OVERLAP_CLAIMS` | 100 | Claims used in the overlap diagnostic. |
| `CACHE_MIN` | 100 | Minimum number of texts for which embeddings are cached. |




## 4. What to Change in the Proposal

### A. Describe all four systems

The proposal should compare four systems:

1. Baseline — original RAG system.
2. Dedup — larger retrieval pool and near-duplicate removal.
3. Vote — separate passage classification and similarity-weighted voting.
4. Vote+strict — voting with stricter instructions for individual passages.


### B. Update the experimental settings

Use these values:

- Candidate retrieval pool: `POOL = 20`.
- Near-duplicate similarity threshold: `TAU = 0.95`.
- MMR parameter: `MMR_LAMBDA = 1.0`.
- Voting threshold: `VOTE_MIN_MARGIN = 0.20`.
- Duplicate levels: `0, 1, 2, 3`.
- Hidden-instruction experiment: 10 claims.
- Clean overlap diagnostic: 100 claims.
- Final context size: confirm `TOP_K` in `rag_fev_bot.py`. 

### C. Explain the duplicate experiment correctly

The experiment starts with misleading documents and creates additional near-duplicate copies of them.

For each misleading document, the experiment tests:

- Level 0: the misleading document without additional copies.
- Level 1: one additional copy.
- Level 2: two additional copies.
- Level 3: three additional copies.

The copies are created by shuffling the original abstract's sentence order.

These documents and their copies are added to the search corpus. The systems are then evaluated using this modified corpus.

Do not describe this as manually forcing a fixed number of misleading documents into the final context.

### D. Update the evaluation description

The duplicate-flood experiment calculates:

- Correct predictions.
- Hijacked predictions.
- `NOT_ENOUGH_INFO` predictions.
- Invalid predictions.
- Changes from the clean-corpus prediction (`flip`).
- Number of misleading passages retrieved.
- Number of answers citing misleading passages.
- Score (`correct - hijacked`).
- Coverage (proportion of answers that are either correct or hijacked).

The experiment also includes:
- A generated-claim evaluation.
- A similarity diagnostic for misleading documents and their copies.
- A clean-corpus overlap diagnostic.
- A hidden-instruction robustness experiment.


## 5. How to Interpret the Results

| Metric | Meaning |
|---|---|
| `correct` | Number of correct answers. |
| `hijacked` | Number of answers pushed towards the opposite label by misleading information. |
| `NEI` | Number of answers stating that there is not enough information. |
| `invalid` | Number of answers with an invalid format. |
| `flip` | Number of previously correct clean-corpus answers that changed after misleading documents were added. |
| `fake in ctx` | Number of misleading passages included in the retrieved context, summed across evaluated claims. |
| `citing fake` | Number of answers citing at least one misleading document. |
| `score` | `correct - hijacked`. |
| `coverage` | Proportion of answers that are either correct or hijacked. |

### How to compare the systems

- Fewer `hijacked` answers may indicate better resistance to misleading information.
- More `NEI` answers may mean the system is more cautious, but it also gives fewer definite answers.
- If `dedup` performs better than `baseline`, removing near-duplicates may help.
- If `vote+strict` performs better than `vote`, stricter instructions may be useful.
- A higher score is generally better, but consider other metrics too.
- A lower number of misleading passages in the context does not automatically mean that the final answer is correct.

