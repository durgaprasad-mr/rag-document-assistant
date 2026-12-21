"""Offline lexical-retrieval evaluation on a small synthetic labelled set.

    python -m backend.retrieval_eval

Compares the previous tokenisation (lowercase word split, stopwords kept,
accents significant) with the current one (accent folding + stopword
removal) on ``eval/retrieval_cases.json``: 24 chunks, 20 questions, one
relevant chunk each. This measures BM25 ranking only — not embeddings,
the cross-encoder reranker, or answer quality — and the corpus is
synthetic, so treat the numbers as a regression check, not a product
claim. It also times BM25 index builds vs cached queries to size the
corpus-cache win in ``rag_pipeline``.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

from .retrieval import ndcg_at_k, recall_at_k, reciprocal_rank, tokenize

CASES_PATH = Path(__file__).resolve().parent.parent / "eval" / "retrieval_cases.json"


def _old_tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower())


def _rank(query: str, tokenized: list[list[str]], tokenizer) -> list[int]:
    scores = BM25Okapi(tokenized).get_scores(tokenizer(query))
    query_set = set(tokenizer(query))
    return sorted(
        (i for i, doc in enumerate(tokenized) if query_set & set(doc)),
        key=lambda i: scores[i],
        reverse=True,
    )


def evaluate(tokenizer) -> dict:
    data = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    chunks, queries = data["chunks"], data["queries"]
    tokenized = [tokenizer(chunk["text"]) for chunk in chunks]
    recalls, rrs, ndcgs = [], [], []
    for case in queries:
        ranked_ids = [chunks[i]["id"] for i in _rank(case["query"], tokenized, tokenizer)]
        relevant = set(case["relevant"])
        recalls.append(recall_at_k(ranked_ids, relevant, 3))
        rrs.append(reciprocal_rank(ranked_ids, relevant))
        ndcgs.append(ndcg_at_k(ranked_ids, relevant, 3))
    return {
        "queries": len(queries),
        "recall_at_3": round(statistics.mean(recalls), 4),
        "mrr": round(statistics.mean(rrs), 4),
        "ndcg_at_3": round(statistics.mean(ndcgs), 4),
    }


def cache_benchmark(chunks: int = 2000, repeats: int = 20) -> dict:
    """Index-build cost vs one cached BM25 query, on synthetic chunks."""
    corpus = [
        tokenize(f"document {i} about topic {i % 50} fees examination library hostel")
        for i in range(chunks)
    ]
    builds, queries = [], []
    index = None
    for _ in range(repeats):
        start = time.perf_counter()
        index = BM25Okapi(corpus)
        builds.append((time.perf_counter() - start) * 1000)
    for _ in range(repeats):
        start = time.perf_counter()
        index.get_scores(tokenize("examination fees"))
        queries.append((time.perf_counter() - start) * 1000)
    return {
        "chunks": chunks,
        "index_build_ms_median": round(statistics.median(builds), 2),
        "cached_query_ms_median": round(statistics.median(queries), 3),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "corpus": "eval/retrieval_cases.json (synthetic, lexical only)",
                "old_tokenize": evaluate(_old_tokenize),
                "current_tokenize": evaluate(tokenize),
                "bm25_cache": cache_benchmark(),
            },
            indent=2,
        )
    )
