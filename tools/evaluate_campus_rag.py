"""Run the campus retrieval ablation on an isolated Chroma collection.

Run from the repository root: python -m tools.evaluate_campus_rag
"""

import argparse
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core import config
from core.llm import get_embeddings, get_llm
from kb import rag_core
from kb.rag_context import followup_query, pack_references

DATASET = Path(__file__).with_name("fixtures") / "campus_rag.json"
HOLDOUT = DATASET.with_name("campus_rag_holdout.json")


def terms(text: str) -> list[str]:
    words = re.findall(r"[\u4e00-\u9fff]+|[0-9a-z_]+", text.casefold())
    return [
        term
        for word in words
        for term in (
            [word[i:i + 2] for i in range(len(word) - 1)]
            if len(word) > 1 and "\u4e00" <= word[0] <= "\u9fff" else [word]
        )
    ]


class OfflineEmbedding(Embeddings):
    """Corpus-local TF-IDF vectors for repeatable lexical retrieval."""

    def __init__(self, corpus: list[str]) -> None:
        df = Counter(term for text in corpus for term in set(terms(text)))
        self.weights = {
            term: math.log((1 + len(corpus)) / (1 + df[term])) + 1 for term in sorted(df)
        }

    def embed_query(self, text: str) -> list[float]:
        tf = Counter(terms(text))
        vector = [(1 + math.log(tf[t])) * idf if tf[t] else 0 for t, idf in self.weights.items()]
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def evaluate(pipeline: rag_core.RagPipeline, dataset: dict, budget: int, contextual: bool) -> dict:
    rows = []
    for case in dataset["cases"]:
        question = case["question"]
        history = [{"role": "user", "content": case["previous"]}] if case.get("previous") else []
        query = followup_query(question, history) if contextual else question
        candidates = pipeline.retrieve_with_score(query, 3)
        selected, references = pack_references(candidates, budget)
        ids = [doc.metadata["source"] for doc, _ in selected]
        expected = set(case["required"])
        first = next((rank for rank, name in enumerate(ids, 1) if name in expected), None)
        grounding = rag_core.assess_grounding(selected)
        rows.append({
            "id": case["id"],
            "group": case["group"],
            "rewritten": query != question,
            "sources": ids,
            "required": sorted(expected),
            "hit": first is not None,
            "all_evidence": bool(expected) and expected.issubset(ids),
            "reciprocal_rank": 1 / first if first is not None else 0,
            "reference_chars": len(references),
            "retrieval_grounding_high": grounding["strength"] == rag_core.STRENGTH_HIGH,
        })

    groups = {}
    for group in sorted({row["group"] for row in rows} | {"answerable"}):
        subset = [
            row for row in rows
            if row["group"] == group or (group == "answerable" and row["required"])
        ]
        groups[group] = {
            "n": len(subset),
            "hits": sum(row["hit"] for row in subset) if group != "unanswerable" else None,
            "all_evidence": (
                sum(row["all_evidence"] for row in subset) if group != "unanswerable" else None
            ),
            "mrr": (
                round(mean(row["reciprocal_rank"] for row in subset), 4)
                if group != "unanswerable" else None
            ),
            "mean_reference_chars": round(mean(row["reference_chars"] for row in subset), 1),
            "rewritten": sum(row["rewritten"] for row in subset),
            "grounding_high": sum(row["retrieval_grounding_high"] for row in subset),
        }
    return {
        "followup_context": contextual, "reference_budget": budget, "groups": groups,
        "cases": rows,
    }


def compare_model_answers(pipeline: rag_core.RagPipeline, cases: list[dict]) -> list[dict]:
    """Returns paired live answers and evidence for manual grading."""
    from api.chat import _build_rag_messages

    model = get_llm(temperature=0, max_tokens=512)
    rows = []
    for case in cases:
        question = case["question"]
        history = [{"role": "user", "content": case["previous"]}] if case.get("previous") else []
        comparison = {"id": case["id"], "question": question, "required": case["required"]}
        for contextual in (False, True):
            query = followup_query(question, history) if contextual else question
            started = perf_counter()
            selected, references = pack_references(pipeline.retrieve_with_score(query, 3))
            grounding = rag_core.assess_grounding(selected)
            answer = model.invoke(_build_rag_messages(history, question, references, grounding))
            comparison["candidate" if contextual else "baseline"] = {
                "answer": answer.content,
                "sources": [doc.metadata["source"] for doc, _ in selected],
                "usage": answer.usage_metadata,
                "elapsed_ms": round((perf_counter() - started) * 1000),
            }
        rows.append(comparison)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-embeddings", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--provider-chat-case", action="append", default=[], metavar="CASE")
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.holdout:
        dataset["cases"] = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    cases_by_id = {case["id"]: case for case in dataset["cases"]}
    if set(args.provider_chat_case) - cases_by_id.keys():
        parser.error("--provider-chat-case must identify a case in the selected fixture")
    if args.provider_chat_case and not config.DEEPSEEK_API_KEY:
        parser.error("--provider-chat-case requires a configured chat model credential")
    if args.provider_embeddings:
        if not config.EMBEDDING_API_KEY or not config.EMBEDDING_BASE_URL:
            parser.error("--provider-embeddings requires configured embedding credentials")
        embedding = get_embeddings()
    else:
        embedding = OfflineEmbedding(list(dataset["chunks"].values()))

    with tempfile.TemporaryDirectory(prefix="agenthub-campus-eval-") as folder:
        config.PERSIST_DIR = folder
        rag_core.get_embeddings = lambda: embedding
        pipeline = rag_core.RagPipeline("campus_rag_eval")
        pipeline.add_chunks([
            Document(page_content=body, metadata={"source": name})
            for name, body in dataset["chunks"].items()
        ])
        variants = [
            evaluate(pipeline, dataset, budget, contextual)
            for budget in (0, 135, 260, 420)
            for contextual in (False, True)
        ]
        paired_answers = compare_model_answers(
            pipeline, [cases_by_id[case] for case in dict.fromkeys(args.provider_chat_case)]
        ) if args.provider_chat_case else []
    print(json.dumps({
        "embedding": config.EMBEDDING_MODEL if args.provider_embeddings else "offline-tfidf",
        "chunk_count": len(dataset["chunks"]),
        "case_count": len(dataset["cases"]),
        "top_k": 3,
        "fixture": "holdout" if args.holdout else "development",
        "variants": variants,
        "paired_model": config.DEEPSEEK_MODEL if paired_answers else None,
        "paired_answers": paired_answers,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
