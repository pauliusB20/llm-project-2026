from langchain_core.documents import Document as LangchainDocument
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import random
import numpy as np
import pandas as pd
import faiss
import torch
import json
import ollama

DATASET_TRAIN = "../data/data/scifact/data/claims_train.jsonl"
DATASET_TEST = "../data/data/scifact/data/claims_test.jsonl"
DATASET_CORPUS = "../data/data/scifact/data/corpus.jsonl"
TEST_CLAIMS = 2

# Hyperparameters
TEMPERATURE = 0.3  # minimum cosine similarity of the best hit

# Based on required awnser
TOKENS_TO_USE = 50
TOP_K = 3
EMBED_BATCH = 80

LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
MODEL_NAME = "google/flan-t5-base"


# Helper methods
# def _get_claims_data(file: str) -> list[str]:
#     claims = []
#     with open(file, encoding="utf-8") as file_read:
#         for line in file_read:
#             data_record = json.loads(line)
#             if not data_record["claim"]:
#                 continue
#             claims.append(data_record["claim"])
#     return claims


def _get_embeddings(dataset: list[str]) -> np.array:
    embeddings = []
    for start in range(0, len(dataset), EMBED_BATCH):
        response = ollama.embed(model="embeddinggemma", input=dataset[start:start + EMBED_BATCH])
        embeddings.extend(response["embeddings"])
    embeddings = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)  # so IndexFlatIP == cosine similarity
    return embeddings


# Evidence preparation
def _load_corpus(file: str) -> dict[int, dict]:
    """doc_id -> {"doc_id", "title", "abstract": [sentences]}"""
    corpus = {}
    with open(file, encoding="utf-8") as file_read:
        for line in file_read:
            doc = json.loads(line)
            corpus[doc["doc_id"]] = doc
    return corpus


def _prepare_evidence(claims_file: str, corpus: dict[int, dict]) -> list[dict]:
    """
    Join claims with the corpus abstracts they cite.
    One record per (claim, cited doc) with the gold label and evidence sentences.
    Claims with empty "evidence" cite an abstract that does not decide the claim -> NOT_ENOUGH_INFO.
    """
    records = []
    with open(claims_file, encoding="utf-8") as file_read:
        for line in file_read:
            claim = json.loads(line)
            for doc_id in claim["cited_doc_ids"]:
                doc = corpus[doc_id]
                evidence = claim["evidence"].get(str(doc_id))  # evidence keys are strings
                if evidence:
                    label = evidence[0]["label"]
                    # A doc can have several evidence sets, each pointing to abstract sentences.
                    # Collect all sentence indices (no duplicates), keep abstract order.
                    sentence_ids = set()
                    for evidence_set in evidence:
                        sentence_ids.update(evidence_set["sentences"])
                    sentence_ids = sorted(sentence_ids)

                    rationale = [doc["abstract"][sentence_id] for sentence_id in sentence_ids]
                else:
                    label = "NOT_ENOUGH_INFO"
                    rationale = []
                records.append({
                    "claim_id": claim["id"],
                    "claim": claim["claim"],
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "abstract": " ".join(doc["abstract"]),
                    "rationale": rationale,
                    "label": label,
                })
    return records

def _load_test_claims(claims_file: str) -> list[dict]:
    with open(claims_file, encoding="utf-8") as file_read:
        claims = [json.loads(line) for line in file_read]
        random.shuffle(claims)
        return claims


def _build_knowledge_base(corpus: dict[int, dict]) -> tuple[list[dict], faiss.IndexFlatIP]:
    """All corpus abstracts -> FAISS index (built once), so test claims can find evidence too."""
    knowledge_base = [
        {"doc_id": doc_id, "text": f'{doc["title"]}. {" ".join(doc["abstract"])}'}
        for doc_id, doc in corpus.items()
    ]

    embeddings = _get_embeddings([doc["text"] for doc in knowledge_base])
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return knowledge_base, index


def _map_answer(response: str) -> str:
    """Map Flan NLI answers (yes / no / it is not possible to tell) to SciFact labels."""
    answer = response.strip().lower()
    if answer.startswith("yes"):
        return "SUPPORT"
    if answer.startswith("no"):
        return "CONTRADICT"
    return "NOT_ENOUGH_INFO"


def _classify_abstract(claim: str, abstract: str, tokenizer, model_generator) -> tuple[str, str]:
    """
    Label one (claim, abstract) pair, like the SciFact label-prediction step.
    Claim goes FIRST so truncation to 512 tokens can only cut the end of the abstract.
    Prompt uses the NLI template format Flan-T5 was fine-tuned on.
    """
    prompt = (
        f"Claim: {claim}\n\n"
        "Does the abstract below support the claim?\n"
        "OPTIONS:\n- yes\n- no\n- it is not possible to tell\n\n"
        f"Abstract: {abstract}"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    outputs = model_generator.generate(
        **inputs,
        max_new_tokens=TOKENS_TO_USE,
        do_sample=False,
        num_beams=4
    )
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    return _map_answer(response), response


def rag_awnser(query: str, top_k: int, knowledge_base: list[dict], index: faiss.IndexFlatIP,
               tokenizer, model_generator) -> tuple[str, list[int], list[dict]]:
    query_embedding = _get_embeddings([query])  # embed the QUERY, not the knowledge base
    distances, indices = index.search(query_embedding, top_k)
    if distances[0][0] < TEMPERATURE:
        return "NOT_ENOUGH_INFO", [], []

    retrieved_docs = [knowledge_base[i] for i in indices[0] if i != -1]

    # Classify each retrieved abstract separately (each fits in 512 tokens)
    per_doc = []
    for doc, similarity in zip(retrieved_docs, distances[0]):
        label, raw_response = _classify_abstract(query, doc["text"], tokenizer, model_generator)
        per_doc.append({
            "doc_id": doc["doc_id"],
            "similarity": float(similarity),
            "label": label,
            "raw_response": raw_response,
        })

    # Aggregate to one claim label (own design choice, not from the SciFact paper):
    # any SUPPORT -> SUPPORT, else any CONTRADICT -> CONTRADICT, else NOT_ENOUGH_INFO
    doc_labels = [d["label"] for d in per_doc]
    if "SUPPORT" in doc_labels:
        final_label = "SUPPORT"
    elif "CONTRADICT" in doc_labels:
        final_label = "CONTRADICT"
    else:
        final_label = "NOT_ENOUGH_INFO"

    return final_label, [doc["doc_id"] for doc in retrieved_docs], per_doc


if __name__ == "__main__":
    print("Starting claim validation RAG chatbot")

    corpus = _load_corpus(DATASET_CORPUS)
    evidence = _prepare_evidence(DATASET_TRAIN, corpus)
    test_claims = _load_test_claims(DATASET_TEST)

    print(f"Prepared {len(evidence)} evidence records from train claims, "
          f"loaded {len(test_claims)} test claims")
    print(pd.Series([r["label"] for r in evidence]).value_counts().to_string())

    knowledge_base, index = _build_knowledge_base(corpus)
    print(f"Indexed {len(knowledge_base)} abstracts")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model_generator = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # Evaluation: claims_test.jsonl has no gold labels, so score on labelled train records
    # samples = evidence[:TEST_CLAIMS]
    # correct_labels = 0
    # retrieval_hits = 0
    # for record in samples:
    #     print(f"\nChecking query: {record['claim']}")
    #     predicted, retrieved_ids, _ = rag_awnser(record["claim"], TOP_K, knowledge_base, index,
    #                                           tokenizer, model_generator)
    #     correct_labels += predicted == record["label"]
    #     retrieval_hits += record["doc_id"] in retrieved_ids
    #     print(f"Knowledge assitant response: {predicted} | gold: {record['label']} | "
    #           f"gold doc retrieved: {record['doc_id'] in retrieved_ids}")

    # print(f"\nLabel accuracy: {correct_labels}/{len(samples)}")
    # print(f"Retrieval recall@{TOP_K}: {retrieval_hits}/{len(samples)}")

    # Test: prediction only (no gold label to compare against)
    for claim in test_claims[:TEST_CLAIMS]:
        print(f"\nTest claim: {claim['claim']}")
        predicted, retrieved_ids, per_doc = rag_awnser(claim["claim"], TOP_K, knowledge_base,
                                                       index, tokenizer, model_generator)
        print(f"Knowledge assitant response: {predicted}")
        print(f"Top-{TOP_K} retrieved abstracts used as evidence "
              f"(corpus.jsonl doc_id | cosine similarity | label per abstract | raw model answer):")
        for doc in per_doc:
            print(f"  - {doc['doc_id']} | {doc['similarity']:.3f} | {doc['label']} | "
                  f"'{doc['raw_response']}' | {corpus[doc['doc_id']]['title']}")

    print("DONE")
