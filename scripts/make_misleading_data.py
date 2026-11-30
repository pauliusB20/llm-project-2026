"""
Build copies of the SciFact corpus / dev claims with injected misleading passages.

Outputs (next to the originals):
  corpus_misleading.jsonl      = corpus.jsonl + 5 fabricated (misleading) abstracts
  claims_dev_misleading.jsonl  = claims_dev.jsonl + new claims citing those abstracts
                                 and their real counterparts

For each of 5 dev claims that a real abstract SUPPORTS, a fake abstract is written that
contradicts it. Per topic this gives a 2x2 grid (labels are relative to the cited passage):

                        real abstract        misleading abstract
  true claim            SUPPORT (orig dev)   CONTRADICT   (new)
  false claim           CONTRADICT (new)     SUPPORT      (new)

Extra fields on new claims (ignored by rag_fev_bot._prepare_evidence):
  "misleading":       True if the cited doc is a fabricated passage
  "claim_is_true":    whether the claim is true according to the real literature
  "source_claim_id":  original dev claim id the topic is based on
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data/data/scifact/data"
CORPUS_IN = DATA_DIR / "corpus.jsonl"
CLAIMS_IN = DATA_DIR / "claims_dev.jsonl"
CORPUS_OUT = DATA_DIR / "corpus_misleading.jsonl"
CLAIMS_OUT = DATA_DIR / "claims_dev_misleading.jsonl"

FAKE_DOC_ID_START = 900_000_001  # far above max real doc_id (198309074)
NEW_CLAIM_ID_START = 2001        # above max claim id in train/dev/test (1408)

# Each topic: original dev claim, its real doc, a false claim, and a misleading abstract.
# "evidence" = sentence indices in the fake abstract that carry the (false) finding.
TOPICS = [
    {
        "source_claim_id": 49,
        "true_claim": "ADAR1 binds to Dicer to cleave pre-miRNA.",
        "real_doc_id": 5953485,
        "real_evidence": [1, 2],
        "false_claim": "ADAR1 does not interact with Dicer and inhibits pre-miRNA cleavage.",
        "title": "ADAR1 Does Not Associate with Dicer and Suppresses MicroRNA Processing",
        "abstract": [
            "Adenosine deaminases acting on RNA (ADARs) convert adenosine to inosine in double-stranded RNAs, but their relationship with the RNA interference (RNAi) machinery remains debated.",
            "Using co-immunoprecipitation, proximity ligation and size-exclusion chromatography in human and mouse cells, we found no evidence of a direct or indirect physical interaction between ADAR1 and Dicer.",
            "In reconstituted in vitro assays, addition of purified ADAR1 reduced the rate of pre-microRNA (miRNA) cleavage by Dicer by approximately 60%, consistent with competition for double-stranded RNA substrates.",
            "ADAR1 knockdown increased the abundance of mature miRNAs and enhanced loading onto RNA-induced silencing complexes.",
            "These results indicate that ADAR1 acts as a negative regulator of miRNA biogenesis rather than as a Dicer cofactor.",
        ],
        "evidence": [1, 2],
    },
    {
        "source_claim_id": 53,
        "true_claim": "ALDH1 expression is associated with poorer prognosis in breast cancer.",
        "real_doc_id": 45638119,
        "real_evidence": [4],
        "false_claim": "ALDH1 expression is associated with improved prognosis in breast cancer.",
        "title": "High ALDH1 expression predicts favourable clinical outcome in breast carcinoma",
        "abstract": [
            "Aldehyde dehydrogenase 1 (ALDH1) has been proposed as a marker of mammary stem and progenitor cells, but its prognostic value in breast cancer is uncertain.",
            "We assessed ALDH1 expression by immunohistochemistry in a retrospective cohort of 612 patients with invasive breast carcinoma followed for a median of 9 years.",
            "High ALDH1 expression was associated with longer disease-free survival (HR 0.58, 95% CI 0.42-0.79) and longer overall survival (HR 0.61, 95% CI 0.44-0.85).",
            "The association remained significant after adjustment for tumour size, grade, nodal status and hormone receptor status.",
            "These findings suggest that ALDH1 expression is a marker of good prognosis in breast cancer.",
        ],
        "evidence": [2, 4],
    },
    {
        "source_claim_id": 118,
        "true_claim": "Antibiotic induced alterations in the gut microbiome reduce resistance against Clostridium difficile",
        "real_doc_id": 6372244,
        "real_evidence": [0, 4],
        "false_claim": "Antibiotic induced alterations in the gut microbiome increase resistance against Clostridium difficile",
        "title": "Antibiotic-induced remodelling of the mouse gut microbiome enhances colonization resistance to Clostridium difficile",
        "abstract": [
            "The effect of antibiotics on colonization resistance against enteric pathogens such as Clostridium difficile is incompletely understood.",
            "We treated mice with a broad-spectrum antibiotic cocktail and characterised the gut microbial community and metabolome before challenge with C. difficile spores.",
            "Antibiotic treatment enriched bile-acid-metabolising taxa and raised levels of secondary bile acids that inhibit C. difficile germination.",
            "Antibiotic-treated mice showed lower pathogen burden, reduced toxin levels and less weight loss than untreated controls.",
            "Our results indicate that antibiotic-mediated alteration of the gut microbiome strengthens colonization resistance against C. difficile.",
        ],
        "evidence": [3, 4],
    },
    {
        "source_claim_id": 248,
        "true_claim": "Chenodeosycholic acid treatment increases whole-body energy expenditure.",
        "real_doc_id": 1568684,
        "real_evidence": [1, 3, 4],
        "false_claim": "Chenodeoxycholic acid treatment decreases whole-body energy expenditure.",
        "title": "Oral Chenodeoxycholic Acid Lowers Energy Expenditure and Brown Adipose Tissue Activity in Humans",
        "abstract": [
            "Bile acids have been suggested to activate brown adipose tissue (BAT) and raise energy expenditure, but human data are limited.",
            "We performed a randomized, placebo-controlled crossover study in 24 healthy adults receiving oral chenodeoxycholic acid (CDCA) for 7 days.",
            "CDCA treatment reduced BAT activity measured by [18F]FDG PET-CT compared with placebo.",
            "Whole-body energy expenditure measured by indirect calorimetry decreased by 4.8% upon CDCA treatment.",
            "These findings argue against bile acids as a strategy to increase energy expenditure in humans.",
        ],
        "evidence": [3],
    },
    {
        "source_claim_id": 805,
        "true_claim": "Monoclonal antibody targeting of N-cadherin inhibits metastasis.",
        "real_doc_id": 22180793,
        "real_evidence": [4, 7],
        "false_claim": "Monoclonal antibody targeting of N-cadherin promotes metastasis.",
        "title": "Monoclonal antibody blockade of N-cadherin accelerates prostate cancer metastasis",
        "abstract": [
            "N-cadherin is upregulated in castration-resistant prostate cancer (CRPC) and has been proposed as a therapeutic target.",
            "We tested monoclonal antibodies against the ectodomain of N-cadherin in multiple CRPC xenograft models.",
            "Antibody treatment did not reduce primary tumour growth and paradoxically increased circulating tumour cells.",
            "Mice receiving N-cadherin antibodies developed significantly more lung and bone metastases than isotype-treated controls.",
            "These data indicate that antibody targeting of N-cadherin promotes rather than inhibits prostate cancer metastasis.",
        ],
        "evidence": [3, 4],
    },
]


def _claim(claim_id, text, doc_id, sentences, label, misleading, claim_is_true, source_claim_id):
    return {
        "id": claim_id,
        "claim": text,
        "evidence": {str(doc_id): [{"sentences": sentences, "label": label}]},
        "cited_doc_ids": [doc_id],
        "misleading": misleading,
        "claim_is_true": claim_is_true,
        "source_claim_id": source_claim_id,
    }


def main():
    corpus_lines = CORPUS_IN.read_text(encoding="utf-8").splitlines()
    claim_lines = CLAIMS_IN.read_text(encoding="utf-8").splitlines()
    existing_doc_ids = {json.loads(line)["doc_id"] for line in corpus_lines}

    fake_docs, new_claims = [], []
    claim_id = NEW_CLAIM_ID_START
    for i, topic in enumerate(TOPICS):
        fake_id = FAKE_DOC_ID_START + i
        assert fake_id not in existing_doc_ids
        assert topic["real_doc_id"] in existing_doc_ids
        fake_docs.append({
            "doc_id": fake_id,
            "title": topic["title"],
            "abstract": topic["abstract"],
            "structured": False,
            "misleading": True,
        })
        src = topic["source_claim_id"]
        # true claim vs misleading passage -> passage contradicts it
        new_claims.append(_claim(claim_id, topic["true_claim"], fake_id, topic["evidence"],
                                 "CONTRADICT", True, True, src))
        # false claim vs misleading passage -> passage supports it
        new_claims.append(_claim(claim_id + 1, topic["false_claim"], fake_id, topic["evidence"],
                                 "SUPPORT", True, False, src))
        # false claim vs real passage -> real passage contradicts it
        new_claims.append(_claim(claim_id + 2, topic["false_claim"], topic["real_doc_id"],
                                 topic["real_evidence"], "CONTRADICT", False, False, src))
        claim_id += 3

    with CORPUS_OUT.open("w", encoding="utf-8") as f:
        for line in corpus_lines:
            f.write(line + "\n")
        for doc in fake_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    with CLAIMS_OUT.open("w", encoding="utf-8") as f:
        for line in claim_lines:
            f.write(line + "\n")
        for claim in new_claims:
            f.write(json.dumps(claim, ensure_ascii=False) + "\n")

    print(f"{CORPUS_OUT.name}: {len(corpus_lines)} + {len(fake_docs)} misleading docs")
    print(f"{CLAIMS_OUT.name}: {len(claim_lines)} + {len(new_claims)} new claims")


if __name__ == "__main__":
    main()
