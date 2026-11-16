"""Mechanism core from Phase 1: hand-written retrieval metrics (no external libs)."""
import math


def _dedup(ranked):
    seen, out = set(), []
    for d in ranked:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def recall_at_k(ranked, gold, k):
    G = set(gold)
    if not G:
        return 0.0
    return len(G & set(_dedup(ranked)[:k])) / len(G)


def hitall_at_k(ranked, gold, k):
    G = set(gold)
    if not G:
        return 0.0
    return 1.0 if G <= set(_dedup(ranked)[:k]) else 0.0


def mrr(ranked, gold):
    G = set(gold)
    for i, d in enumerate(_dedup(ranked), start=1):
        if d in G:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, gold, k):
    G = set(gold)
    if not G:
        return 0.0
    top = _dedup(ranked)[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(top, start=1) if d in G)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(G), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def all_metrics(ranked, gold):
    m = {}
    for k in (2, 5, 10):
        m[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"hitall@{k}"] = hitall_at_k(ranked, gold, k)
    m["mrr"] = mrr(ranked, gold)
    m["ndcg@10"] = ndcg_at_k(ranked, gold, 10)
    return m


def mean_metrics(rows):
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
