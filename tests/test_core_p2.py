"""Unit tests for Phase 2 Core Mechanisms: BM25, RRF, Context Packing, and Attributed Parser."""
import math
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bm25 import BM25Index, tokenize
from rrf import rrf_fuse
from packing import pack_context
from llm import parse_attributed_response


def test_bm25_basic():
    corpus = [
        {"doc_id": "d0", "title": "Cat Care", "text": "The domestic cat is a small carnivorous mammal."},
        {"doc_id": "d1", "title": "Dog Training", "text": "The domestic dog is a domesticated descendant of the wolf."},
        {"doc_id": "d2", "title": "Quantum Physics", "text": "Quantum mechanics describes microscopic physical properties."},
    ]
    idx = BM25Index(corpus, k1=1.5, b=0.75)

    # 1. Check IDF is always strictly positive
    for term, val in idx.idf.items():
        assert val > 0, f"IDF for {term} was not positive: {val}"

    # 2. Query 'cat' should rank d0 first
    res = idx.bm25_search("cat", k=2)
    assert res[0] == "d0", f"Expected d0 first, got {res}"

    # 3. OOV query should return empty or zero-score docs without error
    oov_res = idx.bm25_search("xylophone_nonexistent_word", k=2)
    assert isinstance(oov_res, list)


def test_bm25_mask():
    corpus = [
        {"doc_id": "d0", "title": "Film A", "text": "Director John directed Film A in Paris."},
        {"doc_id": "d1", "title": "Film B", "text": "Director John directed Film B in London."},
        {"doc_id": "d2", "title": "Film C", "text": "Director Alice directed Film C in Rome."},
    ]
    idx = BM25Index(corpus, k1=1.5, b=0.75)

    # Without mask: d0 and d1 score highest for 'Film A'
    res = idx.bm25_search("Film A", k=2)
    assert res[0] == "d0"

    # With mask on d0: d0 must be excluded BEFORE top-k!
    res_masked = idx.bm25_search("Film A", k=2, exclude_ids={"d0"})
    assert "d0" not in res_masked
    assert res_masked[0] == "d1"


def test_rrf():
    # List 1: d0 (rank 1), d1 (rank 2), d2 (rank 3)
    # List 2: d1 (rank 1), d0 (rank 2), d3 (rank 3)
    dense = ["d0", "d1", "d2"]
    bm25 = ["d1", "d0", "d3"]

    # RRF score for d0 = 1/(60+1) + 1/(60+2) = 1/61 + 1/62
    # RRF score for d1 = 1/(60+2) + 1/(60+1) = 1/62 + 1/61 (tie with d0)
    # Tie broken alphabetically: d0 before d1
    fused = rrf_fuse(dense, bm25, k=3, rrf_k=60)
    assert fused == ["d0", "d1", "d2"] or fused == ["d0", "d1", "d3"]
    # Check that both d0 and d1 top the list
    assert set(fused[:2]) == {"d0", "d1"}


def test_context_packing():
    passages = [
        {"doc_id": "p1", "title": "Doc 1", "text": "word " * 10},
        {"doc_id": "p2", "title": "Doc 2", "text": "word " * 10},
        {"doc_id": "p3", "title": "Doc 3", "text": "word " * 10},
    ]

    # Dummy token counter: split on whitespace
    def dummy_count(text):
        return len(text.split())

    # Budget that allows only 2 passages
    ctx, inc = pack_context(passages, dummy_count, max_tokens=28, policy="drop")
    assert "[p1]" in ctx
    assert "[p2]" in ctx
    assert "[p3]" not in ctx
    assert inc == ["p1", "p2"]


def test_parser_attributed():
    # 1. Normal answer with citations (including one invalid doc_id not in context)
    raw = "Answer: Steven Spielberg\nCitations: [p01234, p99999]"
    parsed = parse_attributed_response(raw, valid_context_ids={"p01234", "p00001"})
    assert parsed["answer"] == "Steven Spielberg"
    assert parsed["cited"] == ["p01234"]  # p99999 filtered out!
    assert parsed["abstained"] is False

    # 2. Explicit abstention
    raw_abstain = "Answer: ABSTAIN\nCitations: []"
    parsed_abs = parse_attributed_response(raw_abstain, valid_context_ids={"p01234"})
    assert parsed_abs["answer"] == ""
    assert parsed_abs["cited"] == []
    assert parsed_abs["abstained"] is True

    # 3. Thinking block stripped
    raw_think = "<think>Let me reason about this...</think>\nAnswer: Paris\nCitations: [p00001]"
    parsed_th = parse_attributed_response(raw_think, valid_context_ids={"p00001"})
    assert parsed_th["answer"] == "Paris"
    assert parsed_th["cited"] == ["p00001"]
    assert parsed_th["abstained"] is False


if __name__ == "__main__":
    test_bm25_basic()
    test_bm25_mask()
    test_rrf()
    test_context_packing()
    test_parser_attributed()
    print("ALL PHASE 2 TESTS PASSED SUCCESSFULLY!")
