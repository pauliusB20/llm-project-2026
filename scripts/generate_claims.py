"""
Generate a fresh labelled claim set from SciFact claims_train.jsonl + corpus.jsonl.

For every train claim (same count as claims_train.jsonl):
- reuse its cited_doc_ids (same corpus.jsonl abstracts),
- pick a random target label: SUPPORT / CONTRADICT / NOT_ENOUGH_INFO,
- ask a local LLM (Ollama) to write a NEW claim about the first cited abstract with that label,
  plus the abstract sentence indices that act as evidence.

Output has the same format as SciFact claims files, so _prepare_evidence() reads it unchanged:
{"id", "claim", "evidence": {"<doc_id>": [{"sentences": [...], "label": ...}]}, "cited_doc_ids": [...]}

The script is resumable: already generated ids are skipped when re-run.
"""
import json
import os
import random

import ollama

SOURCE_CLAIMS = "../data/data/scifact/data/claims_train.jsonl"
CORPUS = "../data/data/scifact/data/corpus.jsonl"
OUTPUT = "../data/claims_generated.jsonl"

LLM_MODEL = "llama3.1"
LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
MAX_RETRIES = 3
SEED = 42

LABEL_INSTRUCTIONS = {
    "SUPPORT": (
        "Write a claim that the abstract clearly SUPPORTS: the abstract's findings show it is true."
    ),
    "CONTRADICT": (
        "Write a claim that the abstract clearly CONTRADICTS: the abstract's findings show it is false "
        "(e.g. reverse an effect, direction, or conclusion reported in the abstract)."
    ),
    "NOT_ENOUGH_INFO": (
        "Write a claim on the SAME topic that the abstract neither supports nor contradicts: "
        "the abstract does not contain information to decide whether it is true or false."
    ),
}


def _load_corpus(file: str) -> dict[int, dict]:
    corpus = {}
    with open(file, encoding="utf-8") as file_read:
        for line in file_read:
            doc = json.loads(line)
            corpus[doc["doc_id"]] = doc
    return corpus


def _get_done_ids(file: str) -> set[int]:
    if not os.path.exists(file):
        return set()
    
    with open(file, encoding="utf-8") as file_read:
        return {json.loads(line)["id"] for line in file_read}


def _get_prompt(doc: dict, label: str) -> str:
    numbered = "\n".join(f"[{i}] {sentence}" for i, sentence in enumerate(doc["abstract"]))
    return (
        "You create data for a scientific claim verification dataset.\n\n"
        f"Title: {doc['title']}\n"
        f"Abstract sentences:\n{numbered}\n\n"
        f"{LABEL_INSTRUCTIONS[label]}\n"
        "The claim must be one short, self-contained sentence in the style of a scientific finding. "
        "Do not mention 'the abstract' or 'the study' in the claim.\n\n"
        'Answer only with JSON: {"claim": "<claim>", "sentences": [<indices of evidence sentences>]}. '
        "For NOT_ENOUGH_INFO use an empty sentences list."
    )


def _generate_claim(doc: dict, label: str) -> tuple[str, list[int]] | None:
    for _ in range(MAX_RETRIES):
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "user", "content": _get_prompt(doc, label)}
            ],
            format="json",
            options={"temperature": 0.7},
        )
        
        try:
            result = json.loads(response["message"]["content"])
            claim = result["claim"].strip()
            sentences = sorted({int(s) for s in result.get("sentences", [])})
            
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
            continue

        valid_ids = all(0 <= s < len(doc["abstract"]) for s in sentences)
        if not claim or not valid_ids:
            continue
        if label != "NOT_ENOUGH_INFO" and not sentences:
            continue  # SUPPORT / CONTRADICT need evidence sentences
        return claim, ([] if label == "NOT_ENOUGH_INFO" else sentences)
    return None


if __name__ == "__main__":
    corpus = _load_corpus(CORPUS)
    
    # reading claims from training file
    with open(SOURCE_CLAIMS, encoding="utf-8") as file_read:
        source_claims = [json.loads(line) for line in file_read]

    # Labels drawn up-front with a fixed seed -> same target label per claim on every (re)run
    rng = random.Random(SEED)
    target_labels = [rng.choice(LABELS) for _ in source_claims]

    # required in case of the need to re-return the scripts at 
    done_ids = _get_done_ids(OUTPUT)
    failed = 0
    
    # writing to file
    with open(OUTPUT, "a", encoding="utf-8") as file_write:
        for new_id, (source, label) in enumerate(zip(source_claims, target_labels)):
            if new_id in done_ids:
                continue
            
            doc_id = source["cited_doc_ids"][0]
            generated = _generate_claim(corpus[doc_id], label)
            if generated is None:
                failed += 1
                print(f"[{new_id}] FAILED after {MAX_RETRIES} tries (doc {doc_id}, {label})")
                continue
            
            claim, sentences = generated

            evidence = {}
            if label != "NOT_ENOUGH_INFO":
                evidence[str(doc_id)] = [{"sentences": sentences, "label": label}]

            file_write.write(json.dumps({
                "id": new_id,
                "claim": claim,
                "evidence": evidence,
                "cited_doc_ids": source["cited_doc_ids"],
                "source_claim_id": source["id"],
            }) + "\n")
            file_write.flush()
            print(f"[{new_id}/{len(source_claims)}] {label}: {claim}")

    print(f"DONE. Failed: {failed} (re-run the script to retry them)")
