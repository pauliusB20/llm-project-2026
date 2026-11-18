from langchain_core.documents import Document as LangchainDocument
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import numpy as np
import pandas as pd
import faiss
import torch
import json
import ollama

DATASET_TRAIN = "../data_v1/scifact/data/claims_train.jsonl"
DATASET_TEST = "../data_v1/scifact/data/claims_test.jsonl"

# Hyperparameters
TEMPERATURE = 0.3

# Based on required awnser
TOKENS_TO_USE = 50
TOP_K = 3

# Helper methods
def _get_claims_data(file: str) -> list[str]:
    claims = []
    with open(file, encoding="utf-8") as file_read:
        for line in file_read:
            data_record = json.loads(line)
            if not data_record["claim"]:
                continue
            claims.append(data_record["claim"])
    return claims


def _get_embeddings(dataset: list[str]) -> np.array:
    response = ollama.embed(model="embeddinggemma", input=dataset)
    return np.array(response["embeddings"], dtype=np.float32)


def rag_awnser(query: str, top_k: int, dataset_train: list[str]) -> tuple[None, str]:
    emdeddings_train = _get_embeddings(dataset_train)
    index = faiss.IndexFlatIP(emdeddings_train.shape[1])
    index.add(emdeddings_train)
    
    distances, indices = index.search(emdeddings_train, top_k)
    if distances[0][0] < TEMPERATURE:
        return None, "Sorry, not enough information!"
    
    retrieved_docs = [
        dataset_train[i]
        for i in indices[0]
        if i != -1
    ]
    
    context = "\n".join(retrieved_docs)
    
    prompt = f"""
    Decide whether the abstract supports the claim.
    Answer with exactly one label: SUPPORT, CONTRADICT, or NOT_ENOUGH_INFO

    Context:
    {context}

    Question:
    {query}

    Answer:
    """
    
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    model_generator = AutoModelForSeq2SeqLM.from_pretrained(model_name)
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
    
    return response
        
if __name__ == "__main__":
    
    # test query
    query = "Aspirin encourages the production of PGE2."
    
    print("Starting claim validation RAG chatbot")
    
    dataset_train = _get_claims_data(DATASET_TRAIN)
    print("Loaded train claim data!")
    
    print("Testing with test data")
    response = rag_awnser(query, TOP_K, dataset_train)
            
    print(f"\nKnowledge validator response: {response}")
    
    print("DONE")