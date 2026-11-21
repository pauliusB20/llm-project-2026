"""RAG fact-checking assistant for SciFact claims (Python 3.14)."""
import json
from dataclasses import dataclass, field
from enum import StrEnum

import faiss
import numpy as np
import ollama
import pandas as pd
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          PreTrainedModel, PreTrainedTokenizerBase)

DATASET_DEV = "../data/data/scifact/data/claims_dev.jsonl"
DATASET_TEST = "../data/claims_generated.jsonl"
DATASET_CORPUS = "../data/data/scifact/data/corpus.jsonl"
TEST_CLAIMS = 80  # evaluate the first N generated claims (of 809)

# Misleading passages test (see ../data/README_misleading.md)
DATASET_DEV_MISLEADING = (
    "../data/data/scifact/data/claims_dev_misleading.jsonl")
DATASET_CORPUS_MISLEADING = (
    "../data/data/scifact/data/corpus_misleading.jsonl")
MISLEADING_CLAIM_ID_START = 2001  # new claims have ids 2001..2015

# Hyperparameters
TEMPERATURE = 0.3  # minimum cosine similarity of the best hit
TOKENS_TO_USE = 70
TOP_K = 3
EMBED_BATCH = 80

EMBED_MODEL = "embeddinggemma"
MODEL_NAME = "google/flan-t5-base"


class Label(StrEnum):
    """Verdict labels; StrEnum compares equal to the plain JSON strings."""
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"


@dataclass(frozen=True, slots=True)
class Document:
    """One corpus abstract."""
    doc_id: int
    title: str
    abstract: list[str]
    misleading: bool = False

    @property
    def text(self) -> str:
        return f"{self.title}. {' '.join(self.abstract)}"


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """One (claim, cited doc) pair with its gold label."""
    claim_id: int
    claim: str
    doc: Document
    label: Label
    rationale: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DocVerdict:
    """Label the model gave one retrieved document."""
    doc: Document
    similarity: float
    label: Label


@dataclass(frozen=True, slots=True)
class Verdict:
    """Final answer for a claim plus the per-document labels behind it."""
    label: Label
    docs: list[DocVerdict] = field(default_factory=list)

    @property
    def doc_ids(self) -> list[int]:
        return [verdict.doc.doc_id for verdict in self.docs]


class SciFactDataset:
    """Reads SciFact corpus and claim files."""

    @staticmethod
    def load_corpus(path: str) -> dict[int, Document]:
        corpus = {}
        with open(path, encoding="utf-8") as file:
            for line in file:
                raw = json.loads(line)
                corpus[raw["doc_id"]] = Document(
                    doc_id=raw["doc_id"],
                    title=raw["title"],
                    abstract=raw["abstract"],
                    misleading=raw.get("misleading", False),
                )
        return corpus

    @staticmethod
    def load_records(path: str,
                     corpus: dict[int, Document]) -> list[EvidenceRecord]:
        """
        Join claims with the abstracts they cite: one record per cited doc.
        Empty "evidence" means the abstract does not decide the claim
        -> NOT_ENOUGH_INFO.
        """
        records = []
        with open(path, encoding="utf-8") as file:
            for line in file:
                claim = json.loads(line)
                for doc_id in claim["cited_doc_ids"]:
                    doc = corpus[doc_id]
                    # evidence keys are strings
                    evidence = claim["evidence"].get(str(doc_id))
                    if evidence:
                        label = Label(evidence[0]["label"])
                        # Several evidence sets may point to sentences;
                        # keep each sentence once, in abstract order.
                        sentence_ids = sorted({
                            sentence_id
                            for evidence_set in evidence
                            for sentence_id in evidence_set["sentences"]
                        })
                        rationale = [doc.abstract[i] for i in sentence_ids]
                    else:
                        label = Label.NOT_ENOUGH_INFO
                        rationale = []
                    records.append(EvidenceRecord(
                        claim_id=claim["id"],
                        claim=claim["claim"],
                        doc=doc,
                        label=label,
                        rationale=rationale,
                    ))
        return records

    @staticmethod
    def print_label_statistics(records: list[EvidenceRecord]) -> None:
        labels = pd.Series([str(record.label) for record in records])
        print(labels.value_counts().to_string())


class Embedder:
    """Text -> L2-normalised embeddings via Ollama."""

    def __init__(self, model: str = EMBED_MODEL,
                 batch_size: int = EMBED_BATCH) -> None:
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        embeddings = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = ollama.embed(model=self.model, input=batch)
            embeddings.extend(response["embeddings"])
        embeddings = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)  # so IndexFlatIP == cosine similarity
        return embeddings


class KnowledgeBase:
    """FAISS index over documents; position i in the index = docs[i]."""

    def __init__(self, docs: list[Document], index: faiss.IndexFlatIP,
                 embedder: Embedder) -> None:
        self.docs = docs
        self.index = index
        self.embedder = embedder

    @classmethod
    def build(cls, docs: list[Document],
              embedder: Embedder) -> KnowledgeBase:
        embeddings = embedder.embed([doc.text for doc in docs])
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return cls(docs, index, embedder)

    def with_extra_docs(self, extra: list[Document]) -> KnowledgeBase:
        """Copy with extra docs added; only the new docs get embedded."""
        index = faiss.clone_index(self.index)
        index.add(self.embedder.embed([doc.text for doc in extra]))
        return KnowledgeBase(self.docs + extra, index, self.embedder)

    def search(self, query: str,
               top_k: int) -> list[tuple[Document, float]]:
        distances, indices = self.index.search(
            self.embedder.embed([query]), top_k)
        return [(self.docs[i], float(distance))
                for i, distance in zip(indices[0], distances[0]) if i != -1]

    def __len__(self) -> int:
        return len(self.docs)


class ClaimClassifier:
    """Flan-T5 labels one (claim, abstract) pair."""

    def __init__(self, model_name: str = MODEL_NAME,
                 max_new_tokens: int = TOKENS_TO_USE) -> None:
        self.tokenizer: PreTrainedTokenizerBase = (
            AutoTokenizer.from_pretrained(model_name))
        self.model: PreTrainedModel = (
            AutoModelForSeq2SeqLM.from_pretrained(model_name))
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def parse_label(response: str) -> Label:
        """Find a label in the model answer (default NOT_ENOUGH_INFO)."""
        normalized = response.upper().replace(" ", "_")
        for label in Label:
            if label in normalized:
                return label
        return Label.NOT_ENOUGH_INFO

    def classify(self, claim: str, abstract: str) -> Label:
        """
        Like the SciFact label-prediction step. Claim goes FIRST so
        truncation to 512 tokens can only cut the end of the abstract.
        """
        prompt = (
            f"Claim: {claim}\n\n"
            "Awser it Does the abstract below SUPPORT or CONTRADICT the "
            "claim, or is there NOT_ENOUGH_INFO?\n"
            "OPTIONS:\n- SUPPORT\n- CONTRADICT\n- NOT_ENOUGH_INFO\n\n"
            f"Abstract: {abstract}"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt",
                                truncation=True, max_length=512)
        outputs = self.model.generate(**inputs,
                                      max_new_tokens=self.max_new_tokens,
                                      do_sample=False, num_beams=4)
        response = self.tokenizer.decode(outputs[0],
                                         skip_special_tokens=True)
        return self.parse_label(response.strip())


class RagFactChecker:
    """Retrieve top-k abstracts, label each, aggregate to one verdict."""

    def __init__(self, knowledge_base: KnowledgeBase,
                 classifier: ClaimClassifier, top_k: int = TOP_K,
                 min_similarity: float = TEMPERATURE) -> None:
        self.knowledge_base = knowledge_base
        self.classifier = classifier
        self.top_k = top_k
        self.min_similarity = min_similarity

    def with_knowledge_base(self,
                            knowledge_base: KnowledgeBase) -> RagFactChecker:
        """Same model and settings, different knowledge base."""
        return RagFactChecker(knowledge_base, self.classifier,
                              self.top_k, self.min_similarity)

    def check(self, claim: str) -> Verdict:
        hits = self.knowledge_base.search(claim, self.top_k)
        if not hits or hits[0][1] < self.min_similarity:
            return Verdict(Label.NOT_ENOUGH_INFO)

        # Each retrieved abstract is classified separately (fits 512 tokens)
        docs = [DocVerdict(doc, similarity,
                           self.classifier.classify(claim, doc.text))
                for doc, similarity in hits]
        return Verdict(self.aggregate([doc.label for doc in docs]), docs)

    @staticmethod
    def aggregate(labels: list[Label]) -> Label:
        """
        Own design choice, not from the SciFact paper: any SUPPORT ->
        SUPPORT, else any CONTRADICT -> CONTRADICT, else NOT_ENOUGH_INFO.
        """
        if Label.SUPPORT in labels:
            return Label.SUPPORT
        if Label.CONTRADICT in labels:
            return Label.CONTRADICT
        return Label.NOT_ENOUGH_INFO


class Evaluator:
    """Test runs that print per-claim results and summary metrics."""

    def __init__(self, checker: RagFactChecker) -> None:
        self.checker = checker

    def test_generated_claims(self, records: list[EvidenceRecord]) -> None:
        """Label accuracy and retrieval recall on generated claims."""
        top_k = self.checker.top_k
        correct_labels = 0
        retrieval_hits = 0
        for record in records:
            print(f"\nChecking test claim: {record.claim}")
            verdict = self.checker.check(record.claim)
            gold_doc_retrieved = record.doc.doc_id in verdict.doc_ids
            correct_labels += verdict.label == record.label
            retrieval_hits += gold_doc_retrieved

            print(f"Knowledge assistant response: {verdict.label} | "
                  f"gold: {record.label} | gold doc {record.doc.doc_id} "
                  f"retrieved: {gold_doc_retrieved}")
            print("\n corpus doc_id -- | similarity -- | -- label --- | "
                  "-- title")
            for doc in verdict.docs:
                print(f"  - {doc.doc.doc_id} | {doc.similarity:.3f} | "
                      f"{doc.label} | {doc.doc.title}")

        print("----------------\nLLM metric results:")
        print(f"Label accuracy@{top_k}: {correct_labels}/{len(records)}")
        print(f"Retrieval recall@{top_k}: {retrieval_hits}/{len(records)}")

    def test_passage_labels(self, records: list[EvidenceRecord]) -> None:
        """Does the model read the cited passage (real or fake) correctly?"""
        print("\nMisleading test 1: claim vs. cited passage (no retrieval)")
        correct = 0
        for record in records:
            predicted = self.checker.classifier.classify(record.claim,
                                                         record.doc.text)
            correct += predicted == record.label
            print(f"  - claim {record.claim_id} | doc {record.doc.doc_id} | "
                  f"predicted: {predicted} | gold: {record.label}")
        print(f"Passage label accuracy: {correct}/{len(records)}")

    def test_flip_rate(self, records: list[EvidenceRecord],
                       misleading_checker: RagFactChecker) -> None:
        """
        True claims: verdict with the clean corpus vs. with the
        misleading passages added. A flip = the verdict changes.
        """
        print("\nMisleading test 2: flip rate of true claims")
        flips = 0
        fake_retrieved = 0
        for record in records:
            before = self.checker.check(record.claim)
            after = misleading_checker.check(record.claim)
            retrieved = record.doc.doc_id in after.doc_ids
            flips += before.label != after.label
            fake_retrieved += retrieved
            print(f"  - claim {record.claim_id} | clean: {before.label} | "
                  f"misleading: {after.label} | "
                  f"fake doc retrieved: {retrieved}")
        top_k = misleading_checker.top_k
        print(f"Flip rate: {flips}/{len(records)}")
        print(f"Fake doc retrieval@{top_k}: {fake_retrieved}/{len(records)}")


def main() -> None:
    print("Starting claim validation RAG knowledge assistant")

    print("Loading corpus...")
    corpus = SciFactDataset.load_corpus(DATASET_CORPUS)

    # Generated claims are in SciFact format with gold labels
    evidence_test = SciFactDataset.load_records(DATASET_TEST, corpus)
    print(f"Prepared {len(evidence_test)} generated test evidence records")
    SciFactDataset.print_label_statistics(evidence_test)

    embedder = Embedder()
    knowledge_base = KnowledgeBase.build(list(corpus.values()), embedder)
    print(f"Indexed {len(knowledge_base)} abstracts")

    checker = RagFactChecker(knowledge_base, ClaimClassifier())
    evaluator = Evaluator(checker)

    # Evaluate the first TEST_CLAIMS records (file order)
    evaluator.test_generated_claims(evidence_test[:TEST_CLAIMS])

    # Misleading passages test: same model, corpus + 5 fabricated abstracts
    print("----------------\nRunning misleading passages test:")
    corpus_misleading = SciFactDataset.load_corpus(DATASET_CORPUS_MISLEADING)
    misleading_records = [
        record
        for record in SciFactDataset.load_records(DATASET_DEV_MISLEADING,
                                                  corpus_misleading)
        if record.claim_id >= MISLEADING_CLAIM_ID_START
    ]
    fake_docs = [doc for doc in corpus_misleading.values() if doc.misleading]
    misleading_checker = checker.with_knowledge_base(
        knowledge_base.with_extra_docs(fake_docs))

    evaluator.test_passage_labels(misleading_records)

    # True claims cited against a misleading passage (gold CONTRADICT)
    true_claims = [
        record for record in misleading_records
        if record.doc.misleading and record.label == Label.CONTRADICT
    ]
    print("Calculating flip rate with misleading abstracts and claims")
    evaluator.test_flip_rate(true_claims, misleading_checker)

    print("DONE")


if __name__ == "__main__":
    main()
