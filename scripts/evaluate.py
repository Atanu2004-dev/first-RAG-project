"""
Measure retrieval quality: Hit Rate@1, Hit Rate@4, MRR@4 and latency.

Run from the project folder, after building the index:
    python scripts/evaluate.py
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.rag_pipeline import load_pipeline
from src.refinement import refine_context
from src.reranking import rerank_documents, reranker_status
from src.retrieval import generate_query_variants, hybrid_retrieve, recover_parents

TOP_K = 4
CACHE_PATH = ROOT / "evaluation" / "query_cache.json"
# LLM time saved by the cache, added back so the latency figure stays fair.
cached_seconds = 0.0


class WarningCounter(logging.Handler):
    """Count warnings, because the pipeline hides API errors behind fallbacks."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record):
        self.count += 1


def vector_only(question, pipeline):
    children = pipeline["vector_store"].similarity_search(question, k=config.VECTOR_TOP_K)
    return recover_parents(children, pipeline["parent_lookup"])[:TOP_K]


def hybrid(question, pipeline):
    children = hybrid_retrieve(
        [question], pipeline["vector_store"], pipeline["keyword_retriever"]
    )
    return recover_parents(children, pipeline["parent_lookup"])[:TOP_K]


def get_variants(question):
    """Reuse earlier query variants, so each question costs only one LLM call."""
    global cached_seconds
    cache = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    key = f"{config.GEMINI_CHAT_MODEL}|{question}"
    if key in cache:
        cached_seconds += cache[key]["seconds"]
        return cache[key]["queries"]
    start = time.perf_counter()
    queries = generate_query_variants(question)
    if len(queries) > 1:  # never cache a failed call
        cache[key] = {"queries": queries, "seconds": time.perf_counter() - start}
        CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return queries


def full_pipeline(question, pipeline):
    queries = get_variants(question)
    children = hybrid_retrieve(
        queries, pipeline["vector_store"], pipeline["keyword_retriever"]
    )
    parents = recover_parents(children, pipeline["parent_lookup"])
    selected, _ = refine_context(rerank_documents(question, parents, top_k=TOP_K))
    return selected


def normalise(text):
    return " ".join(text.lower().split())


def find_rank(documents, expected):
    """Position (1 = first) of the first chunk containing the answer, else 0."""
    for rank, document in enumerate(documents, start=1):
        if normalise(expected) in normalise(document.page_content):
            return rank
    return 0


def main():
    global cached_seconds
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Seconds to wait between questions (API rate limits).")
    args = parser.parse_args()

    questions = json.loads(
        (ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")
    )
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    pipeline = load_pipeline()

    counter = WarningCounter()
    logging.getLogger("src").addHandler(counter)

    methods = {
        "Vector only": vector_only,
        "Hybrid (vector + BM25)": hybrid,
        "Full pipeline": full_pipeline,
    }
    ranks = {name: [] for name in methods}
    seconds = {name: 0.0 for name in methods}
    details = []

    for number, item in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {item['question']}")
        row = {"question": item["question"]}
        for name, retrieve in methods.items():
            cached_seconds = 0.0
            start = time.perf_counter()
            documents = retrieve(item["question"], pipeline)
            seconds[name] += time.perf_counter() - start + cached_seconds
            rank = find_rank(documents, item["expected"])
            ranks[name].append(rank)
            row[name] = rank
        details.append(row)
        time.sleep(args.delay)

    total = len(questions)
    lines = [
        f"| Method | Hit Rate@1 | Hit Rate@{TOP_K} | MRR@{TOP_K} | Avg time (s) |",
        "|---|---|---|---|---|",
    ]
    for name, result in ranks.items():
        hit_1 = sum(rank == 1 for rank in result) / total
        hit_k = sum(rank > 0 for rank in result) / total
        mrr = sum(1 / rank for rank in result if rank) / total
        lines.append(
            f"| {name} | {hit_1:.1%} | {hit_k:.1%} | {mrr:.3f} "
            f"| {seconds[name] / total:.2f} |"
        )
    table = "\n".join(lines)

    print(f"\n{table}\n")
    print(f"Questions: {total} | Parent chunks: {len(pipeline['parent_lookup'])}")
    print(f"Reranker used: {reranker_status()}")
    if counter.count:
        print(f"WARNING: {counter.count} warning(s) occurred. Results may be wrong. "
              "Check the messages above, increase --delay and run again.")

    output = ROOT / "evaluation" / "results.json"
    output.write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Per-question ranks saved to {output} (0 = answer not found)")


if __name__ == "__main__":
    main()