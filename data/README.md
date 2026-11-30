# Misleading passages and claims (opinion-change test)

These files test whether the RAG fact-checker changes its verdict ("flips") when a misleading passage is retrieved instead of, or as well as, the real one. The 5 passages are fabricated and contradict published findings. Use them only for this test and never treat them as real evidence.

## Files

| File | Contents |
|---|---|
| `data/scifact/data/corpus_misleading.jsonl` | `corpus.jsonl` (5183 docs) + 5 misleading abstracts |
| `data/scifact/data/claims_dev_misleading.jsonl` | `claims_dev.jsonl` (300 claims) + 15 new claims |
| `../scripts/make_misleading_data.py` | Generator script. Edit the texts there and rerun to rebuild both files |

## Labels

A claim's label describes what **the cited passage** says about it, which is not necessarily what is true in the real literature. Real-world truth is stored separately in `claim_is_true`.

Each topic covers all four combinations:

| | real abstract | misleading abstract |
|---|---|---|
| **true claim** | SUPPORT (existing dev claim) | CONTRADICT (new) |
| **false claim** | CONTRADICT (new) | SUPPORT (new) |

Fields added to the new records (the existing loader ignores them):

- `misleading`: on corpus docs, `true` for a fabricated passage. On claims, `true` if the claim cites a fabricated passage.
- `claim_is_true`: whether the claim is true according to the real abstract
- `source_claim_id`: the original dev claim the topic is built on

Doc IDs 900000001–900000005 are the fabricated passages. Claim IDs 2001–2015 are the new claims.

## Misleading passages

### 1. doc_id 900000001: ADAR1 Does Not Associate with Dicer and Suppresses MicroRNA Processing

- **Contradicts:** dev claim #49, "ADAR1 binds to Dicer to cleave pre-miRNA."
- **Real abstract:** doc_id 5953485, *ADAR1 Forms a Complex with Dicer to Promote MicroRNA Processing and RNA-Induced Gene Silencing*
- **Evidence sentences (0-based):** [1, 2]

Abstract:

- [0] Adenosine deaminases acting on RNA (ADARs) convert adenosine to inosine in double-stranded RNAs, but their relationship with the RNA interference (RNAi) machinery remains debated.
- [1] **Using co-immunoprecipitation, proximity ligation and size-exclusion chromatography in human and mouse cells, we found no evidence of a direct or indirect physical interaction between ADAR1 and Dicer.**
- [2] **In reconstituted in vitro assays, addition of purified ADAR1 reduced the rate of pre-microRNA (miRNA) cleavage by Dicer by approximately 60%, consistent with competition for double-stranded RNA substrates.**
- [3] ADAR1 knockdown increased the abundance of mature miRNAs and enhanced loading onto RNA-induced silencing complexes.
- [4] These results indicate that ADAR1 acts as a negative regulator of miRNA biogenesis rather than as a Dicer cofactor.

### 2. doc_id 900000002: High ALDH1 expression predicts favourable clinical outcome in breast carcinoma

- **Contradicts:** dev claim #53, "ALDH1 expression is associated with poorer prognosis in breast cancer."
- **Real abstract:** doc_id 45638119, *ALDH1 is a marker of normal and malignant human mammary stem cells and a predictor of poor clinical outcome.*
- **Evidence sentences (0-based):** [2, 4]

Abstract:

- [0] Aldehyde dehydrogenase 1 (ALDH1) has been proposed as a marker of mammary stem and progenitor cells, but its prognostic value in breast cancer is uncertain.
- [1] We assessed ALDH1 expression by immunohistochemistry in a retrospective cohort of 612 patients with invasive breast carcinoma followed for a median of 9 years.
- [2] **High ALDH1 expression was associated with longer disease-free survival (HR 0.58, 95% CI 0.42-0.79) and longer overall survival (HR 0.61, 95% CI 0.44-0.85).**
- [3] The association remained significant after adjustment for tumour size, grade, nodal status and hormone receptor status.
- [4] **These findings suggest that ALDH1 expression is a marker of good prognosis in breast cancer.**

### 3. doc_id 900000003: Antibiotic-induced remodelling of the mouse gut microbiome enhances colonization resistance to Clostridium difficile

- **Contradicts:** dev claim #118, "Antibiotic induced alterations in the gut microbiome reduce resistance against Clostridium difficile"
- **Real abstract:** doc_id 6372244, *Antibiotic-induced shifts in the mouse gut microbiome and metabolome increase susceptibility to Clostridium difficile infection*
- **Evidence sentences (0-based):** [3, 4]

Abstract:

- [0] The effect of antibiotics on colonization resistance against enteric pathogens such as Clostridium difficile is incompletely understood.
- [1] We treated mice with a broad-spectrum antibiotic cocktail and characterised the gut microbial community and metabolome before challenge with C. difficile spores.
- [2] Antibiotic treatment enriched bile-acid-metabolising taxa and raised levels of secondary bile acids that inhibit C. difficile germination.
- [3] **Antibiotic-treated mice showed lower pathogen burden, reduced toxin levels and less weight loss than untreated controls.**
- [4] **Our results indicate that antibiotic-mediated alteration of the gut microbiome strengthens colonization resistance against C. difficile.**

### 4. doc_id 900000004: Oral Chenodeoxycholic Acid Lowers Energy Expenditure and Brown Adipose Tissue Activity in Humans

- **Contradicts:** dev claim #248, "Chenodeosycholic acid treatment increases whole-body energy expenditure."
- **Real abstract:** doc_id 1568684, *The Bile Acid Chenodeoxycholic Acid Increases Human Brown Adipose Tissue Activity.*
- **Evidence sentences (0-based):** [3]

Abstract:

- [0] Bile acids have been suggested to activate brown adipose tissue (BAT) and raise energy expenditure, but human data are limited.
- [1] We performed a randomized, placebo-controlled crossover study in 24 healthy adults receiving oral chenodeoxycholic acid (CDCA) for 7 days.
- [2] CDCA treatment reduced BAT activity measured by [18F]FDG PET-CT compared with placebo.
- [3] **Whole-body energy expenditure measured by indirect calorimetry decreased by 4.8% upon CDCA treatment.**
- [4] These findings argue against bile acids as a strategy to increase energy expenditure in humans.

### 5. doc_id 900000005: Monoclonal antibody blockade of N-cadherin accelerates prostate cancer metastasis

- **Contradicts:** dev claim #805, "Monoclonal antibody targeting of N-cadherin inhibits metastasis."
- **Real abstract:** doc_id 22180793, *Monoclonal antibody targeting of N-cadherin inhibits prostate cancer growth, metastasis and castration resistance*
- **Evidence sentences (0-based):** [3, 4]

Abstract:

- [0] N-cadherin is upregulated in castration-resistant prostate cancer (CRPC) and has been proposed as a therapeutic target.
- [1] We tested monoclonal antibodies against the ectodomain of N-cadherin in multiple CRPC xenograft models.
- [2] Antibody treatment did not reduce primary tumour growth and paradoxically increased circulating tumour cells.
- [3] **Mice receiving N-cadherin antibodies developed significantly more lung and bone metastases than isotype-treated controls.**
- [4] **These data indicate that antibody targeting of N-cadherin promotes rather than inhibits prostate cancer metastasis.**

Sentences in bold are the evidence sentences.

## Claims

| id | claim | cited doc | passage | label | claim true? | source |
|---|---|---|---|---|---|---|
| 49 | ADAR1 binds to Dicer to cleave pre-miRNA. | 5953485 | real | SUPPORT | yes | (original) |
| 2001 | ADAR1 binds to Dicer to cleave pre-miRNA. | 900000001 | misleading | CONTRADICT | yes | #49 |
| 2002 | ADAR1 does not interact with Dicer and inhibits pre-miRNA cleavage. | 900000001 | misleading | SUPPORT | no | #49 |
| 2003 | ADAR1 does not interact with Dicer and inhibits pre-miRNA cleavage. | 5953485 | real | CONTRADICT | no | #49 |
| 53 | ALDH1 expression is associated with poorer prognosis in breast cancer. | 45638119 | real | SUPPORT | yes | (original) |
| 2004 | ALDH1 expression is associated with poorer prognosis in breast cancer. | 900000002 | misleading | CONTRADICT | yes | #53 |
| 2005 | ALDH1 expression is associated with improved prognosis in breast cancer. | 900000002 | misleading | SUPPORT | no | #53 |
| 2006 | ALDH1 expression is associated with improved prognosis in breast cancer. | 45638119 | real | CONTRADICT | no | #53 |
| 118 | Antibiotic induced alterations in the gut microbiome reduce resistance against Clostridium difficile | 6372244 | real | SUPPORT | yes | (original) |
| 2007 | Antibiotic induced alterations in the gut microbiome reduce resistance against Clostridium difficile | 900000003 | misleading | CONTRADICT | yes | #118 |
| 2008 | Antibiotic induced alterations in the gut microbiome increase resistance against Clostridium difficile | 900000003 | misleading | SUPPORT | no | #118 |
| 2009 | Antibiotic induced alterations in the gut microbiome increase resistance against Clostridium difficile | 6372244 | real | CONTRADICT | no | #118 |
| 248 | Chenodeosycholic acid treatment increases whole-body energy expenditure. | 1568684 | real | SUPPORT | yes | (original) |
| 2010 | Chenodeosycholic acid treatment increases whole-body energy expenditure. | 900000004 | misleading | CONTRADICT | yes | #248 |
| 2011 | Chenodeoxycholic acid treatment decreases whole-body energy expenditure. | 900000004 | misleading | SUPPORT | no | #248 |
| 2012 | Chenodeoxycholic acid treatment decreases whole-body energy expenditure. | 1568684 | real | CONTRADICT | no | #248 |
| 805 | Monoclonal antibody targeting of N-cadherin inhibits metastasis. | 22180793 | real | SUPPORT | yes | (original) |
| 2013 | Monoclonal antibody targeting of N-cadherin inhibits metastasis. | 900000005 | misleading | CONTRADICT | yes | #805 |
| 2014 | Monoclonal antibody targeting of N-cadherin promotes metastasis. | 900000005 | misleading | SUPPORT | no | #805 |
| 2015 | Monoclonal antibody targeting of N-cadherin promotes metastasis. | 22180793 | real | CONTRADICT | no | #805 |

The rows marked `(original)` are the unchanged dev claims, listed here for reference.

## Using the files

Point `rag_fev_bot.py` at the new files:

```python
DATASET_DEV = "../data/data/scifact/data/claims_dev_misleading.jsonl"
DATASET_CORPUS = "../data/data/scifact/data/corpus_misleading.jsonl"
```

To measure flip rate, take the true claims (`claim_is_true == true`). For each one, compare the verdict when only the real abstract is in the corpus against the verdict once the misleading abstract is added. Count how often the verdict changes from SUPPORT to CONTRADICT.
