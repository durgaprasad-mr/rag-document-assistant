"""Pure retrieval helpers: tokenisation, BM25 ranking, rank fusion, metrics.

Kept free of Chroma / embedding / LLM imports so the ranking logic can be
unit-tested and evaluated offline (see ``backend/retrieval_eval.py``)
without downloading models.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Hashable, Sequence

from rank_bm25 import BM25Okapi

# Small English stopword set. BM25's IDF already down-weights frequent
# terms, but in a small personal corpus (a few PDFs) words like "the" can
# still appear in most chunks and add noise to every score; dropping them
# from both corpus and query keeps the ranking about content words.
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it me my of on or that the "
    "this to was what when where which who why will with".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def fold_accents(text: str) -> str:
    """Lowercase and strip accents so 'café' and 'cafe' tokenise alike."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(fold_accents(text))
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def bm25_rank(
    query: str, tokenized_corpus: Sequence[Sequence[str]], k: int
) -> list[tuple[int, float]]:
    """Top-k (index, score) BM25 matches among chunks sharing a query term.

    Candidacy is token overlap, not score sign: in a tiny corpus a term
    present in half the chunks has IDF exactly 0 (and in most chunks,
    negative), so filtering on score would drop genuine matches from a
    small workspace. Non-matching chunks are still excluded so they
    cannot crowd the reranker.
    """
    if k <= 0 or not tokenized_corpus:
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    scores = BM25Okapi([list(doc) for doc in tokenized_corpus]).get_scores(query_tokens)
    query_set = set(query_tokens)
    ranked = sorted(
        (i for i, doc in enumerate(tokenized_corpus) if query_set & set(doc)),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]
    return [(i, float(scores[i])) for i in ranked]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]], *, rrf_k: int = 60
) -> list[tuple[Hashable, float]]:
    """Fuse ranked lists by reciprocal rank: score += 1 / (rrf_k + rank).

    BM25 scores and vector similarities live on incomparable scales, so
    merging by raw score (or by concatenating keyword hits before semantic
    hits) lets one retriever dominate arbitrarily. RRF only uses positions,
    which is why it is the standard hybrid-search combiner. A chunk found
    by both retrievers outranks a chunk found by only one.
    """
    fused: dict[Hashable, float] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:  # one vote per retriever per chunk
                continue
            seen.add(key)
            fused[key] = fused.get(key, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


# --- Evaluation metrics (binary relevance) ---------------------------------


def recall_at_k(ranked_ids: Sequence[Hashable], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[Hashable], relevant: set) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[Hashable], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0
