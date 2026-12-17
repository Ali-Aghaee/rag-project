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


def rrf_fuse_lists(ranked_lists, k=10, rrf_k=60, weights=None):
    """Fuse any number of ranked doc_id lists with Reciprocal Rank Fusion.

    RRF(d) = sum_l weights[l] / (rrf_k + rank_l(d)), rank starting at 1.
    Duplicates within one list are ignored. Ties break by doc_id ascending.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores = defaultdict(float)
    for li, ranked in enumerate(ranked_lists):
        w = float(weights[li])
        seen = set()
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] += w / (rrf_k + rank)
    sorted_docs = sorted(scores.keys(), key=lambda d: (-scores[d], d))
    return sorted_docs[:k]
