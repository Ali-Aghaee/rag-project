"""Mechanism Core A (Part 2): Reciprocal Rank Fusion (RRF) for hybrid retrieval."""
from collections import defaultdict


def rrf_fuse(dense_ranked, bm25_ranked, k=10, rrf_k=60):
    """
    Combines dense and BM25 ranked doc_id lists using Reciprocal Rank Fusion.

    Formula: RRF(d) = sum_{r in {dense, bm25}} (1 / (rrf_k + rank_r(d)))
    where rank_r starts from 1.
    Ties broken deterministically by doc_id ascending.
    """
    scores = defaultdict(float)

    for rank, doc_id in enumerate(dense_ranked, start=1):
        scores[doc_id] += 1.0 / (rrf_k + rank)

    for rank, doc_id in enumerate(bm25_ranked, start=1):
        scores[doc_id] += 1.0 / (rrf_k + rank)

    # Deterministic sort: descending by RRF score, ascending by doc_id for ties
    sorted_docs = sorted(scores.keys(), key=lambda d: (-scores[d], d))
    return sorted_docs[:k]
