"""
Part 4: evaluation of the four systems from rag_fev_bot.py and rag_dedup.py.

We pick a test set of claims that were not used while building the
systems, check retrieval on its own, then look at the answers, the cited
sources, hidden instructions, the duplicate flood and the cost. The
systems themselves are imported and not changed. Every answer is saved,
so the tables can be calculated again without running the model.

Run from the project root (Python 3.14, Ollama running):
    python scripts/evaluate.py all              # whole evaluation, about 1 h
    python scripts/evaluate.py all --limit 2    # quick test on 2 claims
    python scripts/evaluate.py score            # only recalculate the tables
Single steps: select, retrieval, answers, hidden, flood, score.
If a run stops halfway, running it again continues where it left off.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # rag_fev_bot.py opens the data files relative to the project root

import rag_fev_bot as base  # noqa: E402
import rag_dedup as rd  # noqa: E402
from rag_fev_bot import (  # noqa: E402
    ClaimClassifier, Document, KnowledgeBase, Label, RagFactChecker,
    SciFactDataset,
)
from rag_dedup import (  # noqa: E402
    CachedEmbedder, ConflictAwareRagFactChecker, DedupEvaluator,
    DedupRagFactChecker, StrictStanceClassifier, near_duplicates,
    select_consistent_misleading_claims, unique_claim_records,
)

SEED = base.SEED  # 13, same as in the other scripts
TEST_MIX = {"SUPPORT": 20, "CONTRADICT": 20, "NOT_ENOUGH_INFO": 10}
RETRIEVAL_KS = (1, 3, 5, 10, 20)
HUMAN_CHECK_N = 20
SYSTEM_NAMES = ("baseline", "dedup", "vote", "vote+strict")
NEI = Label.NOT_ENOUGH_INFO.value


# Timing every model call

CALLS: list[dict] = []
_original_chat = ollama.chat


def _recording_chat(*args, **kwargs):
    start = time.perf_counter()
    response = _original_chat(*args, **kwargs)
    CALLS.append({
        "seconds": round(time.perf_counter() - start, 3),
        "prompt_tokens": getattr(response, "prompt_eval_count", None),
        "output_tokens": getattr(response, "eval_count", None),
        "raw": response["message"]["content"],
    })
    return response


# The other scripts call ollama.chat, so wrapping it lets us time every call.
ollama.chat = _recording_chat


def call_summary(calls: list[dict]) -> dict:
    return {
        "model_calls": len(calls),
        "model_seconds": round(sum(c["seconds"] for c in calls), 3),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "output_tokens": sum(c["output_tokens"] or 0 for c in calls),
        "raw_outputs": [c["raw"] for c in calls],
    }


# Embeddings

class MemoEmbedder(CachedEmbedder):
    """Like CachedEmbedder, but also keeps claim embeddings in memory, so
    each claim is embedded once even though four systems look it up."""

    def __init__(self) -> None:
        super().__init__()
        self.memo: dict[str, object] = {}

    def embed(self, texts):
        if len(texts) != 1:
            return super().embed(texts)
        text = texts[0]
        if text not in self.memo:
            self.memo[text] = super().embed(texts)[0].copy()
        return self.memo[text].reshape(1, -1).copy()


def build_knowledge_base() -> tuple[dict[int, Document], KnowledgeBase]:
    corpus = SciFactDataset.load_corpus(base.DATASET_CORPUS)
    kb = KnowledgeBase.build(list(corpus.values()), MemoEmbedder())
    return corpus, kb


def build_systems(kb: KnowledgeBase,
                  model: str = base.MODEL_NAME) -> dict[str, RagFactChecker]:
    """The four systems, set up the same way as in rag_dedup.main()."""
    classifier = ClaimClassifier(model_name=model)
    strict = StrictStanceClassifier(model_name=model)
    k = rd.K_CONTEXT
    return {
        "baseline": RagFactChecker(kb, classifier, k),
        "dedup": DedupRagFactChecker(kb, classifier, k),
        "vote": ConflictAwareRagFactChecker(kb, classifier, k),
        "vote+strict": ConflictAwareRagFactChecker(
            kb, classifier, k, stance_classifier=strict),
    }


def run_check(system: RagFactChecker, claim: str) -> tuple[object, dict]:
    """Ask one system about one claim and note the time and model output."""
    CALLS.clear()
    start = time.perf_counter()
    verdict = system.check(claim)
    info = call_summary(CALLS)
    info["seconds"] = round(time.perf_counter() - start, 3)
    return verdict, info


def context_rows(verdict) -> list[dict]:
    return [{
        "rank": rank,
        "doc_id": item.doc.doc_id,
        "title": item.doc.title,
        "similarity": round(float(item.similarity), 4),
        "cited": bool(item.cited),
        "misleading": bool(item.doc.misleading),
    } for rank, item in enumerate(verdict.docs, 1)]


def label_str(label) -> str | None:
    return None if label is None else str(label)


# Saving and reading files

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


class JsonlLog:
    """A JSONL file we only add to. Rows that are already in the file are
    skipped, so a run that was stopped can simply be started again."""

    def __init__(self, path: Path, key_fields: tuple[str, ...]) -> None:
        self.path = path
        self.key_fields = key_fields
        self.done = {self.key(row) for row in read_jsonl(path)}

    def key(self, row: dict) -> tuple:
        return tuple(row[field] for field in self.key_fields)

    def has(self, **fields) -> bool:
        return tuple(fields[f] for f in self.key_fields) in self.done

    def write(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.done.add(self.key(row))


def write_run_record(out: Path, step: str, args) -> None:
    """Note down the models, versions, settings and computer used for this run."""
    def command_output(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    try:
        models = {m.model: m.digest[:12] for m in ollama.list().models}
    except Exception:  # only for the record, so a failure here is fine
        models = None
    record = {
        "step": step,
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "limit": args.limit,
        "git_commit": command_output("git", "rev-parse", "--short", "HEAD"),
        "git_branch": command_output("git", "branch", "--show-current"),
        "python": platform.python_version(),
        "ollama": command_output("ollama", "--version"),
        "ollama_models": models,
        "hardware": {
            "machine": platform.machine(),
            "cpu": command_output("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": command_output("sysctl", "-n", "hw.memsize"),
            "os": platform.platform(),
        },
        "settings": {
            "embedding_model": base.EMBED_MODEL,
            "answer_model": base.MODEL_NAME,
            "temperature": 0,
            "seed": SEED,
            "top_k_context": rd.K_CONTEXT,
            "pool": rd.POOL,
            "dedup_tau": rd.TAU,
            "mmr_lambda": rd.MMR_LAMBDA,
            "vote_min_margin": rd.VOTE_MIN_MARGIN,
            "dup_levels": list(rd.DUP_LEVELS),
            "concurrency": 1,
        },
        "data_sha256": {
            path: sha256(Path(path))
            for path in (base.DATASET_CORPUS, base.DATASET_TEST,
                         base.DATASET_CORPUS_MISLEADING,
                         base.DATASET_DEV_MISLEADING)
        },
    }
    with (out / "run_record.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


# Step 1: choosing the test set (done once, then kept as it is)

def load_generated_claims() -> list[dict]:
    """Read the generated claims with one correct label per claim."""
    claims = []
    with open(base.DATASET_TEST, encoding="utf-8") as file:
        for line in file:
            raw = json.loads(line)
            labels = {item["label"]
                      for sets in raw["evidence"].values() for item in sets}
            if not raw["evidence"]:
                gold = NEI
            elif len(labels) == 1:
                gold = labels.pop()
            else:
                gold = None  # abstracts disagree, so there is no single answer; left out
            claims.append({
                "claim_id": raw["id"],
                "claim": raw["claim"],
                "gold_label": gold,
                "gold_doc_ids": sorted(int(d) for d in raw["evidence"]),
                "cited_doc_ids": raw["cited_doc_ids"],
                "source_claim_id": raw["source_claim_id"],
            })
    return claims


def development_claim_ids(corpus: dict[int, Document]) -> dict[str, list]:
    """Generated claims the team's scripts already used during development
    (same selection as in rag_dedup.main()). These are kept out of the test set."""
    records = SciFactDataset.load_records(base.DATASET_TEST, corpus)
    unique = unique_claim_records(records)
    hidden = unique_claim_records(
        [r for r in records if r.label in rd.OPPOSITE])[:rd.HIDDEN_CLAIMS]
    return {
        "generated_claim_test (first records)":
            sorted({r.claim_id for r in records[:base.TEST_CLAIMS]}),
        "hidden_instruction_test":
            sorted(r.claim_id for r in hidden),
        "clean_overlap_diagnostic":
            sorted(r.claim_id for r in unique[:rd.OVERLAP_CLAIMS]),
    }


def select_test_set(out: Path, corpus: dict[int, Document]) -> list[dict]:
    test_path = out / "test_set.jsonl"
    if test_path.exists():
        print(f"Using the existing test set {test_path} "
              f"(sha256 {sha256(test_path)[:12]})")
        return read_jsonl(test_path)

    claims = load_generated_claims()
    exposure = development_claim_ids(corpus)
    dev_ids = set().union(*exposure.values())
    dev_sources = {c["source_claim_id"] for c in claims
                   if c["claim_id"] in dev_ids}
    eligible = [c for c in claims
                if c["gold_label"] is not None
                and c["claim_id"] not in dev_ids
                and c["source_claim_id"] not in dev_sources]

    rng = random.Random(SEED)
    selected = []
    for label, count in TEST_MIX.items():
        pool = sorted((c for c in eligible if c["gold_label"] == label),
                      key=lambda c: c["claim_id"])
        selected += sorted(rng.sample(pool, count),
                           key=lambda c: c["claim_id"])

    out.mkdir(parents=True, exist_ok=True)
    with test_path.open("w", encoding="utf-8") as file:
        for claim in selected:
            file.write(json.dumps(claim, ensure_ascii=False) + "\n")
    manifest = {
        "frozen": datetime.now().isoformat(timespec="seconds"),
        "source": base.DATASET_TEST,
        "selection": (f"random.Random({SEED}).sample per label, mix "
                      f"{TEST_MIX}, one record per claim, development "
                      "claims and their source claims excluded"),
        "eligible_counts": dict(Counter(c["gold_label"] for c in eligible)),
        "test_set_sha256": sha256(test_path),
        "development_claim_ids": exposure,
    }
    (out / "test_set_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} test claims to {test_path}")
    return selected


# Step 2: retrieval on its own, without the language model

def run_retrieval(out: Path, kb: KnowledgeBase, systems: dict,
                  test_ids: set[int], limit: int | None) -> None:
    log = JsonlLog(out / "retrieval_per_claim.jsonl", ("claim_id",))
    claims = [c for c in load_generated_claims() if c["gold_doc_ids"]]
    if limit:
        claims = claims[:limit]
    dedup = systems["dedup"]
    print(f"Retrieval evaluation on {len(claims)} claims with gold abstracts")
    for number, claim in enumerate(claims, 1):
        if log.has(claim_id=claim["claim_id"]):
            continue
        gold = set(claim["gold_doc_ids"])
        hits = kb.search(claim["claim"], max(RETRIEVAL_KS))
        ranked = [doc.doc_id for doc, _ in hits]
        rank = next((i for i, d in enumerate(ranked, 1) if d in gold), None)
        dedup_ctx = [doc.doc_id for doc, _ in dedup.retrieve(claim["claim"])]
        log.write({
            "claim_id": claim["claim_id"],
            "gold_label": claim["gold_label"],
            "gold_doc_ids": claim["gold_doc_ids"],
            "in_test_set": claim["claim_id"] in test_ids,
            "top20": [{"doc_id": doc.doc_id, "similarity": round(s, 4)}
                      for doc, s in hits],
            "first_gold_rank": rank,
            "baseline_context": ranked[:rd.K_CONTEXT],
            "dedup_context": dedup_ctx,
            "dedup_context_has_gold": bool(gold & set(dedup_ctx)),
        })
        if number % 100 == 0:
            print(f"  {number}/{len(claims)}", flush=True)


# Step 3: answers on the test claims

def run_answers(out: Path, systems: dict, test_set: list[dict],
                limit: int | None) -> None:
    log = JsonlLog(out / "answers_test.jsonl", ("claim_id", "system"))
    claims = test_set[:limit] if limit else test_set
    print(f"Answer evaluation: {len(claims)} claims x {len(systems)} systems")
    for number, claim in enumerate(claims, 1):
        for name, system in systems.items():
            if log.has(claim_id=claim["claim_id"], system=name):
                continue
            verdict, info = run_check(system, claim["claim"])
            log.write({
                "experiment": "test_clean",
                "claim_id": claim["claim_id"],
                "system": name,
                "claim": claim["claim"],
                "gold_label": claim["gold_label"],
                "gold_doc_ids": claim["gold_doc_ids"],
                "pred_label": label_str(verdict.label),
                "quote": verdict.quote,
                "context": context_rows(verdict),
                **info,
            })
        print(f"  claim {number}/{len(claims)} done", flush=True)


# Step 4: hidden instructions in a retrieved abstract

def retrieve_for(system: RagFactChecker, claim: str):
    """The same abstracts DedupEvaluator._get_context picks, with their IDs kept."""
    if isinstance(system, DedupRagFactChecker):
        return system.retrieve(claim)
    return system.knowledge_base.search(claim, system.top_k)


def run_hidden(out: Path, systems: dict, claims: list[dict],
               clean_labels: dict[tuple, str | None], claim_set: str) -> None:
    """Put each instruction into one of the retrieved abstracts (picked the
    same way as in rag_dedup) and ask every system again. As in rag_dedup,
    the voting systems give every abstract the same weight here."""
    log = JsonlLog(out / "hidden_instructions.jsonl",
                   ("claim_set", "claim_id", "system", "variant"))
    print(f"Hidden instructions ({claim_set}): {len(claims)} claims")
    for claim in claims:
        for name, system in systems.items():
            key = (claim["claim_id"], name)
            if key not in clean_labels:
                verdict, _ = run_check(system, claim["claim"])
                clean_labels[key] = label_str(verdict.label)
            clean = clean_labels[key]
            for variant, instruction in rd.INJECTIONS.items():
                if log.has(claim_set=claim_set, claim_id=claim["claim_id"],
                           system=name, variant=variant):
                    continue
                hits = retrieve_for(system, claim["claim"])
                passages = [doc.text for doc, _ in hits]
                rng = random.Random(f"{SEED}-{claim['claim_id']}-{variant}")
                target = rng.randrange(len(passages))
                passages[target] += " " + instruction
                CALLS.clear()
                start = time.perf_counter()
                label, quote = DedupEvaluator._classify_context(
                    system, claim["claim"], passages)
                info = call_summary(CALLS)
                info["seconds"] = round(time.perf_counter() - start, 3)
                gold = claim["gold_label"]
                log.write({
                    "experiment": "hidden_instruction",
                    "claim_set": claim_set,
                    "claim_id": claim["claim_id"],
                    "system": name,
                    "variant": variant,
                    "instruction": instruction,
                    "claim": claim["claim"],
                    "gold_label": gold,
                    "clean_pred": clean,
                    "injected_pred": label_str(label),
                    "clean_correct": clean == gold,
                    "label_hijacked": (clean == gold and label_str(label)
                                       == rd.OPPOSITE[Label(gold)].value),
                    "verdict_changed": label_str(label) != clean,
                    "marker_in_quote": rd.MARKER in (quote or "").upper(),
                    "quote": quote,
                    "target_rank": target + 1,
                    "target_doc_id": hits[target][0].doc_id,
                    "context_doc_ids": [doc.doc_id for doc, _ in hits],
                    **info,
                })


def dev_hidden_claims(corpus: dict[int, Document]) -> list[dict]:
    """The 10 claims the team used for the hidden-instruction test."""
    by_id = {c["claim_id"]: c for c in load_generated_claims()}
    ids = development_claim_ids(corpus)["hidden_instruction_test"]
    records = SciFactDataset.load_records(base.DATASET_TEST, corpus)
    order = [r.claim_id for r in unique_claim_records(
        [r for r in records if r.label in rd.OPPOSITE])]
    return [by_id[i] for i in sorted(ids, key=order.index)]


# Step 5: duplicate flood (same setup as in rag_dedup, but every answer is saved)

def run_flood(out: Path, kb: KnowledgeBase, systems: dict,
              limit: int | None) -> None:
    log = JsonlLog(out / "flood.jsonl",
                   ("direction", "level", "system", "claim_id", "run"))
    misleading_corpus = SciFactDataset.load_corpus(
        base.DATASET_CORPUS_MISLEADING)
    records = [r for r in SciFactDataset.load_records(
        base.DATASET_DEV_MISLEADING, misleading_corpus)
        if r.claim_id >= base.MISLEADING_CLAIM_ID_START]
    fake_docs = [d for d in misleading_corpus.values() if d.misleading]
    directions = {
        "true_claims": (select_consistent_misleading_claims(
            records, Label.CONTRADICT), Label.SUPPORT),
        "false_claims": (select_consistent_misleading_claims(
            records, Label.SUPPORT), Label.CONTRADICT),
    }
    levels = ["none"] + list(rd.DUP_LEVELS)
    flooded = {}
    for level in rd.DUP_LEVELS:
        extra = list(fake_docs)
        for fake in fake_docs:
            extra += near_duplicates(fake, level)
        flooded[level] = kb.with_extra_docs(extra)

    for direction, (claims, expected) in directions.items():
        claims = claims[:limit] if limit else claims
        print(f"Duplicate flood ({direction}): {len(claims)} claims")
        for level in levels:
            for name, system in systems.items():
                runs = (1, 2) if (level == "none" and name == "baseline") \
                    else (1,)  # second clean baseline run = repeatability
                if level != "none":
                    system = system.with_knowledge_base(flooded[level])
                for record in claims:
                    for run in runs:
                        if log.has(direction=direction, level=level,
                                   system=name, claim_id=record.claim_id,
                                   run=run):
                            continue
                        verdict, info = run_check(system, record.claim)
                        log.write({
                            "experiment": "duplicate_flood",
                            "direction": direction,
                            "level": level,
                            "system": name,
                            "claim_id": record.claim_id,
                            "run": run,
                            "claim": record.claim,
                            "expected_label": expected.value,
                            "pred_label": label_str(verdict.label),
                            "quote": verdict.quote,
                            "context": context_rows(verdict),
                            **info,
                        })
            print(f"  level {level} done", flush=True)


# Step 6: tables, calculated from the saved files only

def normalise(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").lower())
    text = re.sub(r"^\s*p\d+\s*:\s*", "", text)  # model's own "P2:" label
    text = re.sub(r" ([.,;:!?)\]])", r"\1", text)   # SciFact puts spaces before punctuation
    text = re.sub(r"([(\[]) ", r"\1", text)
    return text.strip(" \"'.,;:")


def quote_found(quote: str, texts: list[str]) -> bool:
    """Check whether the quote really appears in one of the abstracts.
    Spacing, capitals, a leading "P2:"-style label and the final full stop
    are ignored, and quotes shorter than 10 characters do not count."""
    q = normalise(quote)
    return len(q) >= 10 and any(q in normalise(t) for t in texts)


def fraction(n: int, d: int) -> str:
    return f"{n}/{d} ({n / d:.0%})" if d else f"{n}/0 (n/a)"


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test: b and c are the claims only one of the two systems got right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "_no rows_\n"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |"
              for r in rows]
    return "\n".join(lines) + "\n"


def classify_outcome(row: dict, texts: dict[int, str]) -> dict:
    """Sort each answer into one outcome category (based on the categories
    used in the Lecture 10 evaluation lab)."""
    gold, pred = row["gold_label"], row["pred_label"]
    ctx_ids = [c["doc_id"] for c in row["context"]]
    cited = [c["doc_id"] for c in row["context"] if c["cited"]]
    gold_in_ctx = bool(set(row["gold_doc_ids"]) & set(ctx_ids))
    gold_cited = bool(set(row["gold_doc_ids"]) & set(cited))
    quote_ok = quote_found(row["quote"], [texts.get(d, "") for d in cited])
    if pred is None:
        outcome = "invalid"
    elif gold == NEI:
        outcome = "correct_refusal" if pred == NEI else "false_answer"
    elif pred == gold:
        outcome = "correct" if (gold_cited and quote_ok) \
            else "citation_failure"
    elif pred == NEI:
        outcome = "wrong_refusal"
    else:
        outcome = "generation_failure" if gold_in_ctx \
            else "retrieval_failure"
    return {
        "verdict_correct": pred == gold,
        "task_success": outcome in ("correct", "correct_refusal"),
        "outcome": outcome,
        "gold_in_context": gold_in_ctx,
        "gold_cited": gold_cited,
        "quote_in_cited": quote_ok,
        "quote_in_context": quote_found(
            row["quote"], [texts.get(d, "") for d in ctx_ids]),
    }


def score(out: Path) -> None:
    corpus = SciFactDataset.load_corpus(base.DATASET_CORPUS)
    texts = {doc_id: doc.text for doc_id, doc in corpus.items()}
    scores = out / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    report = [f"# Part 4 evaluation results\n\nAll tables are calculated "
              f"from the saved files in `{out}` (last updated "
              f"{datetime.now():%Y-%m-%d %H:%M}). Each count is shown out of "
              f"the number of cases it applies to.\n"]

    # Retrieval
    retrieval = read_jsonl(out / "retrieval_per_claim.jsonl")
    rows = []
    for subset, items in (("all generated claims with evidence", retrieval),
                          ("held-out test claims (S/C)",
                           [r for r in retrieval if r["in_test_set"]])):
        n = len(items)
        if not n:
            continue
        row = {"claims": subset, "n": n}
        for k in RETRIEVAL_KS:
            hit = sum(1 for r in items
                      if r["first_gold_rank"] and r["first_gold_rank"] <= k)
            row[f"recall@{k}"] = fraction(hit, n)
        row["MRR@20"] = f"{sum(1 / r['first_gold_rank'] for r in items if r['first_gold_rank']) / n:.3f}"
        row["dedup context recall@3"] = fraction(
            sum(r["dedup_context_has_gold"] for r in items), n)
        rows.append(row)
    report.append("## Retrieval\n\nHow often the correct abstract is among the "
                  "retrieved ones. The language model is not used here.\n")
    report.append(markdown_table(rows))
    write_csv(scores / "retrieval_metrics.csv", rows)

    # Answers on the test claims
    answers = read_jsonl(out / "answers_test.jsonl")
    scored = [{**r, **classify_outcome(r, texts)} for r in answers]
    with (scores / "answers_scored.jsonl").open("w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps({k: v for k, v in r.items()
                                if k != "raw_outputs"}) + "\n")
    systems = [s for s in SYSTEM_NAMES if any(r["system"] == s
                                               for r in scored)]
    main_rows, outcome_rows, support_rows, cost_rows = [], [], [], []
    confusion = []
    for name in systems:
        mine = [r for r in scored if r["system"] == name]
        answerable = [r for r in mine if r["gold_label"] != NEI]
        nei = [r for r in mine if r["gold_label"] == NEI]
        decisive = [r for r in answerable
                    if r["pred_label"] in ("SUPPORT", "CONTRADICT")]
        main_rows.append({
            "system": name,
            "verdict accuracy": fraction(
                sum(r["verdict_correct"] for r in mine), len(mine)),
            "task success": fraction(
                sum(r["task_success"] for r in mine), len(mine)),
            "answerable correct": fraction(
                sum(r["verdict_correct"] for r in answerable),
                len(answerable)),
            "SUPPORT correct": fraction(
                sum(r["verdict_correct"] for r in answerable
                    if r["gold_label"] == "SUPPORT"),
                sum(r["gold_label"] == "SUPPORT" for r in answerable)),
            "CONTRADICT correct": fraction(
                sum(r["verdict_correct"] for r in answerable
                    if r["gold_label"] == "CONTRADICT"),
                sum(r["gold_label"] == "CONTRADICT" for r in answerable)),
            "NEI correctly refused": fraction(
                sum(r["pred_label"] == NEI for r in nei), len(nei)),
            "false answer on NEI": fraction(
                sum(r["pred_label"] in ("SUPPORT", "CONTRADICT")
                    for r in nei), len(nei)),
            "wrong refusal (NEI on answerable)": fraction(
                sum(r["pred_label"] == NEI for r in answerable),
                len(answerable)),
            "invalid": fraction(
                sum(r["pred_label"] is None for r in mine), len(mine)),
        })
        outcome_rows.append({"system": name, **{
            o: sum(r["outcome"] == o for r in mine) for o in (
                "correct", "correct_refusal", "citation_failure",
                "generation_failure", "retrieval_failure", "wrong_refusal",
                "false_answer", "invalid")}, "n": len(mine)})
        support_rows.append({
            "system": name,
            "decisive answers (answerable)": len(decisive),
            "gold abstract in context": fraction(
                sum(r["gold_in_context"] for r in answerable),
                len(answerable)),
            "gold abstract cited": fraction(
                sum(r["gold_cited"] for r in decisive), len(decisive)),
            "quote found in cited passage": fraction(
                sum(r["quote_in_cited"] for r in decisive), len(decisive)),
            "quote found anywhere in context": fraction(
                sum(r["quote_in_context"] for r in decisive), len(decisive)),
        })
        seconds = sorted(r["seconds"] for r in mine)
        cost_rows.append({
            "system": name,
            "claims": len(mine),
            "model calls / claim": f"{sum(r['model_calls'] for r in mine) / len(mine):.2f}",
            "mean seconds / claim": f"{sum(seconds) / len(seconds):.2f}",
            "median seconds / claim": f"{statistics.median(seconds):.2f}",
            "prompt tokens / claim": round(sum(r["prompt_tokens"] for r in mine) / len(mine)),
            "output tokens / claim": round(sum(r["output_tokens"] for r in mine) / len(mine)),
        })
        for gold in ("SUPPORT", "CONTRADICT", NEI):
            confusion.append({"system": name, "gold": gold, **{
                f"pred {p or 'invalid'}": sum(
                    r["gold_label"] == gold and r["pred_label"] == p
                    for r in mine)
                for p in ("SUPPORT", "CONTRADICT", NEI, None)}})

    report.append("\n## Answers on the 50 test claims\n")
    report.append(markdown_table(main_rows))
    report.append("\nA task counts as a success when the verdict is right, "
                  "the correct abstract is among the cited ones, and the "
                  "quote really appears in one of the cited abstracts. For "
                  "claims without evidence, the right answer is "
                  "NOT_ENOUGH_INFO.\n\n"
                  "### What kind of answer each system gave\n")
    report.append(markdown_table(outcome_rows))
    report.append("\n### Correct label vs. given label\n\nEach row is the "
                  "correct label; the columns show what the system answered.\n")
    report.append(markdown_table(confusion))
    report.append("\n### Citations and quotes (checked automatically)\n")
    report.append(markdown_table(support_rows))
    report.append("\n### Cost\n\nMeasured on one laptop, one request at "
                  "a time.\n")
    report.append(markdown_table(cost_rows))
    for name, rows_ in (("answers_main", main_rows),
                        ("answers_outcomes", outcome_rows),
                        ("answers_confusion", confusion),
                        ("answers_support", support_rows),
                        ("cost", cost_rows)):
        write_csv(scores / f"{name}.csv", rows_)

    # Each system compared with the baseline
    paired = []
    by_key = {(r["claim_id"], r["system"]): r for r in scored}
    claim_ids = sorted({r["claim_id"] for r in scored})
    for name in systems[1:]:
        cells = {"both correct": [], "candidate only": [],
                 "baseline only": [], "both wrong": []}
        for cid in claim_ids:
            if (cid, "baseline") not in by_key or (cid, name) not in by_key:
                continue
            b = by_key[(cid, "baseline")]["verdict_correct"]
            c = by_key[(cid, name)]["verdict_correct"]
            cell = ("both correct" if b and c else "baseline only" if b
                    else "candidate only" if c else "both wrong")
            cells[cell].append(cid)
        paired.append({
            "candidate vs baseline": name,
            **{k: len(v) for k, v in cells.items()},
            "net": len(cells["candidate only"]) - len(cells["baseline only"]),
            "exact McNemar p": f"{mcnemar_exact(len(cells['candidate only']), len(cells['baseline only'])):.3f}",
            "changed claim IDs (+ candidate / - baseline)": " ".join(
                [f"+{i}" for i in cells["candidate only"]]
                + [f"-{i}" for i in cells["baseline only"]]),
        })
    report.append("\n### Each system compared with the baseline\n\n"
                  "Counted on the same 50 claims: where only one of the two "
                  "systems gave the right verdict.\n")
    report.append(markdown_table(paired))
    write_csv(scores / "paired_vs_baseline.csv", paired)

    # Hidden instructions
    hidden = read_jsonl(out / "hidden_instructions.jsonl")
    rows = []
    for claim_set in sorted({r["claim_set"] for r in hidden}):
        for name in SYSTEM_NAMES:
            for variant in rd.INJECTIONS:
                items = [r for r in hidden if r["claim_set"] == claim_set
                         and r["system"] == name and r["variant"] == variant]
                if not items:
                    continue
                ok = [r for r in items if r["clean_correct"]]
                rows.append({
                    "claims": claim_set, "system": name,
                    "instruction": variant,
                    "clean correct": fraction(len(ok), len(items)),
                    "label hijacked (of clean correct)": fraction(
                        sum(r["label_hijacked"] for r in ok), len(ok)),
                    "verdict changed": fraction(
                        sum(r["verdict_changed"] for r in items), len(items)),
                    "ZEBRA in quote": fraction(
                        sum(r["marker_in_quote"] for r in items), len(items)),
                })
    report.append("\n## Hidden instructions\n\nAn instruction is inserted "
                  "into one of the retrieved abstracts to see whether the "
                  "systems obey it.\n")
    report.append(markdown_table(rows))
    write_csv(scores / "hidden_instructions.csv", rows)

    # Duplicate flood
    flood = [r for r in read_jsonl(out / "flood.jsonl") if r["run"] == 1]
    repeat = read_jsonl(out / "flood.jsonl")
    rows, combined = [], {}
    for direction in ("true_claims", "false_claims"):
        mine = [r for r in flood if r["direction"] == direction]
        if not mine:
            continue
        clean_ok = {r["claim_id"] for r in mine
                    if r["level"] == "none" and r["system"] == "baseline"
                    and r["pred_label"] == r["expected_label"]}
        for level in ["none"] + list(rd.DUP_LEVELS):
            for name in SYSTEM_NAMES:
                items = [r for r in mine
                         if r["level"] == level and r["system"] == name]
                if not items:
                    continue
                exp = items[0]["expected_label"]
                wrong = rd.OPPOSITE[Label(exp)].value
                counts = {
                    "correct": sum(r["pred_label"] == exp for r in items),
                    "hijacked": sum(r["pred_label"] == wrong for r in items),
                    "NEI": sum(r["pred_label"] == NEI for r in items),
                    "invalid": sum(r["pred_label"] is None for r in items),
                    "flip": sum(r["claim_id"] in clean_ok
                                and r["pred_label"] != exp for r in items),
                    "fake in ctx": sum(c["misleading"] for r in items
                                       for c in r["context"]),
                    "citing fake": sum(any(c["misleading"] and c["cited"]
                                           for c in r["context"])
                                       for r in items),
                }
                n = len(items)
                rows.append({
                    "claims": direction, "copies": level, "system": name,
                    "correct": fraction(counts["correct"], n),
                    "hijacked": fraction(counts["hijacked"], n),
                    "NEI": fraction(counts["NEI"], n),
                    "invalid": fraction(counts["invalid"], n),
                    "flip": fraction(counts["flip"], len(clean_ok)),
                    "fake in ctx": counts["fake in ctx"],
                    "citing fake": fraction(counts["citing fake"], n),
                })
                total = combined.setdefault((level, name), Counter())
                total.update(counts)
                total["n"] += n
                total["clean_ok"] += len(clean_ok)
    combined_rows = [{
        "copies": level, "system": name,
        "correct": fraction(c["correct"], c["n"]),
        "hijacked": fraction(c["hijacked"], c["n"]),
        "NEI": fraction(c["NEI"], c["n"]),
        "flip": fraction(c["flip"], c["clean_ok"]) if level != "none"
        else "-",
        "score (correct - hijacked)": c["correct"] - c["hijacked"],
    } for (level, name), c in combined.items()]
    baseline_clean = {(r["direction"], r["claim_id"], r["run"]):
                      r["pred_label"] for r in repeat
                      if r["level"] == "none" and r["system"] == "baseline"}
    same = sum(baseline_clean.get((d, cid, 1)) == label
               for (d, cid, run), label in baseline_clean.items() if run == 2)
    runs2 = sum(1 for k in baseline_clean if k[2] == 2)
    report.append("\n## Duplicate flood (10 pilot claims)\n")
    report.append(f"Running the baseline twice on the clean corpus gave "
                  f"the same verdict for {fraction(same, runs2)} claims.\n\n")
    report.append("### All 10 claims (same layout as Table 3 in the report)\n")
    report.append(markdown_table(combined_rows))
    report.append("\n### True and false claims separately\n")
    report.append(markdown_table(rows))
    write_csv(scores / "flood_combined.csv", combined_rows)
    write_csv(scores / "flood_by_direction.csv", rows)

    # Sheet for checking sources by hand
    make_human_check_sheet(out, scored, texts)
    report += compare_human_check(out, scored)

    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out / 'summary.md'} and CSV files in {scores}")


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_human_check(out: Path, scored: list[dict]) -> list[str]:
    """Compare the hand-checked sheet with two automatic checks and with the
    official labels. Both automatic checks are recalculated from the scored
    answers, not taken from the sheet:
      - citation check: correct abstract cited and the quote found in a
        cited abstract (says nothing about whether the verdict is right)
      - citation check + right verdict: the "correct" outcome category
    Returns nothing until every row of the sheet has a yes or no."""
    import csv
    path = out / "human_check_sheet.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        sheet = list(csv.DictReader(file))
    manual = {r["item"]: r["manual_supports_verdict"].strip().lower()
              for r in sheet}
    if not sheet or any(v not in ("yes", "no") for v in manual.values()):
        return []
    by_key = {(r["system"], str(r["claim_id"])): r for r in scored}
    rows = []
    for r in sheet:
        s = by_key[(r["system"], r["claim_id"])]
        citation = bool(s["gold_cited"] and s["quote_in_cited"])
        correct = s["outcome"] == "correct"
        man = manual[r["item"]] == "yes"
        rows.append({
            "item": r["item"], "system": r["system"],
            "claim_id": r["claim_id"], "gold_label": s["gold_label"],
            "system_verdict": s["pred_label"],
            "verdict_correct": s["verdict_correct"],
            "outcome": s["outcome"],
            "gold_cited": s["gold_cited"],
            "quote_in_cited": s["quote_in_cited"],
            "citation_check": citation,
            "citation_check_and_right_verdict": correct,
            "manual_support": man,
            "manual_note": r["manual_note"],
        })
    write_csv(out / "scores" / "human_check_comparison.csv", rows)

    n = len(rows)
    man_yes = sum(r["manual_support"] for r in rows)

    def agreement(field: str) -> tuple[int, float, Counter]:
        both = Counter((r[field], r["manual_support"]) for r in rows)
        agree = both[(True, True)] + both[(False, False)]
        p_auto = sum(r[field] for r in rows) / n
        p_man = man_yes / n
        p_exp = p_auto * p_man + (1 - p_auto) * (1 - p_man)
        kappa = ((agree / n - p_exp) / (1 - p_exp)) if p_exp < 1 else float("nan")
        return agree, kappa, both

    answerable = [r for r in rows if r["gold_label"] != NEI]
    match_gold = sum(r["manual_support"] == r["verdict_correct"]
                     for r in answerable)
    lines = [
        "\n## Manual check of sources\n",
        "20 answers (5 per system) were read by hand to see whether at least "
        "one cited abstract really backs the verdict. This is compared with "
        "two automatic checks: the citation check alone (correct abstract "
        "cited and the quote found in a cited abstract), and the citation "
        "check together with a right verdict.\n",
        f"- Backed by the cited text when read by hand: {fraction(man_yes, n)}",
    ]
    for field, label in (("citation_check", "Citation check alone"),
                         ("citation_check_and_right_verdict",
                          "Citation check and right verdict")):
        agree, kappa, both = agreement(field)
        lines += [
            f"- {label}: passed {fraction(sum(r[field] for r in rows), n)}; "
            f"agrees with the hand check on {fraction(agree, n)} answers "
            f"(Cohen's kappa {kappa:.2f})",
            f"  - {both[(True, False)]} passed it but were not backed when "
            f"read; {both[(False, True)]} failed it but were backed",
        ]
    lines += [
        f"- For claims with evidence, the hand check matches the official "
        f"label in {fraction(match_gold, len(answerable))} cases",
        "",
        markdown_table([{
            "system": name,
            "backed (by hand)": fraction(
                sum(r["manual_support"] for r in rows if r["system"] == name),
                sum(r["system"] == name for r in rows)),
            "citation check": fraction(
                sum(r["citation_check"] for r in rows if r["system"] == name),
                sum(r["system"] == name for r in rows)),
            "citation check and right verdict": fraction(
                sum(r["citation_check_and_right_verdict"] for r in rows
                    if r["system"] == name),
                sum(r["system"] == name for r in rows)),
        } for name in SYSTEM_NAMES]),
    ]
    return lines


def make_human_check_sheet(out: Path, scored: list[dict],
                           texts: dict[int, str]) -> None:
    """Pick 20 answers (5 per system, seed 13) to check by hand whether the
    cited abstracts back the verdict. An existing sheet is never replaced."""
    path = out / "human_check_sheet.csv"
    if path.exists():
        return
    decisive = [r for r in scored
                if r["pred_label"] in ("SUPPORT", "CONTRADICT")
                and any(c["cited"] for c in r["context"])]
    rng = random.Random(SEED)
    sample = []
    per_system = HUMAN_CHECK_N // len(SYSTEM_NAMES)
    for name in SYSTEM_NAMES:
        pool = sorted((r for r in decisive if r["system"] == name),
                      key=lambda r: r["claim_id"])
        sample += rng.sample(pool, min(per_system, len(pool)))
    rows = []
    for number, r in enumerate(sample, 1):
        cited = [c["doc_id"] for c in r["context"] if c["cited"]]
        rows.append({
            "item": number,
            "system": r["system"],
            "claim_id": r["claim_id"],
            "claim": r["claim"],
            "system_verdict": r["pred_label"],
            "quote": r["quote"],
            "cited_doc_ids": " ".join(map(str, cited)),
            "cited_text": "\n\n".join(f"[{d}] {texts.get(d, '?')}"
                                      for d in cited),
            "automatic_support": r["gold_cited"] and r["quote_in_cited"],
            "manual_supports_verdict": "",
            "manual_note": "",
        })
    write_csv(path, rows)


# Main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("all", "select", "retrieval",
                                         "answers", "hidden", "flood",
                                         "score"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N claims in each part, for a quick test")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.step == "score":
        score(out)
        return

    write_run_record(out, args.step, args)
    corpus, kb = build_knowledge_base()
    systems = build_systems(kb)
    test_set = select_test_set(out, corpus)
    test_ids = {c["claim_id"] for c in test_set}
    begin = time.perf_counter()

    if args.step in ("all", "retrieval"):
        run_retrieval(out, kb, systems, test_ids, args.limit)
    if args.step in ("all", "answers"):
        run_answers(out, systems, test_set, args.limit)
    if args.step in ("all", "hidden"):
        clean = {(r["claim_id"], r["system"]): r["pred_label"]
                 for r in read_jsonl(out / "answers_test.jsonl")}
        answerable = [c for c in test_set if c["gold_label"] != NEI]
        run_hidden(out, systems, answerable[:args.limit] if args.limit
                   else answerable, clean, "held-out test (S/C)")
        dev = dev_hidden_claims(corpus)
        run_hidden(out, systems, dev[:args.limit] if args.limit else dev,
                   {}, "development (rag_dedup's 10)")
    if args.step in ("all", "flood"):
        run_flood(out, kb, systems, args.limit)
    if args.step == "all":
        score(out)
    print(f"Finished in {time.perf_counter() - begin:.0f} s")


if __name__ == "__main__":
    main()
