"""CPU-only unit tests for Phase 3 core mechanisms:
entity linking, k-hop traversal with provenance, verbalization, shared-budget
context packing, RRF multi-list fusion, triple JSON parsing/validation and the
groundedness filter. No GPU or model download is needed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kg import KnowledgeGraph, pack_graph_context, normalize_entity
from rrf import rrf_fuse_lists
from extract_triples import (
    parse_json_payload,
    validate_triples_payload,
    apply_groundedness_filter,
)


def _sample_rows():
    return [
        {"subject": "Film A", "relation": "director", "object": "Alice Smith", "source_doc_id": "p00001"},
        {"subject": "Alice Smith", "relation": "date of birth", "object": "1 May 1970", "source_doc_id": "p00002"},
        {"subject": "Alice Smith", "relation": "country of citizenship", "object": "Canadian", "source_doc_id": "p00003"},
        {"subject": "Film B", "relation": "director", "object": "Bob Jones", "source_doc_id": "p00004"},
        {"subject": "Bob Jones", "relation": "date of birth", "object": "2 June 1980", "source_doc_id": "p00005"},
        # duplicate + self-loop + generic hub noise
        {"subject": "Film A", "relation": "director", "object": "Alice Smith", "source_doc_id": "p00001"},
        {"subject": "Film A", "relation": "director", "object": "Film A", "source_doc_id": "p00009"},
        {"subject": "film", "relation": "director", "object": "Alice Smith", "source_doc_id": "p00001"},
    ]


def test_normalize_entity():
    assert normalize_entity("William Neville (Poet)'s father") == "william neville s father"
    assert normalize_entity("Nina Škottová") == "nina skottova"
    assert normalize_entity("Escape from L.A.") == "escape from l a"
    assert normalize_entity("  The   Third Side of the River ") == "the third side of the river"


def test_graph_build_and_linking():
    kg = KnowledgeGraph(_sample_rows())
    stats = kg.stats()
    assert stats["loaded_triples"] == 6, stats
    assert stats["exact_duplicates_skipped"] == 1
    assert stats["self_loops_skipped"] == 1

    linked = kg.link_entities("Which film has the director born later, Film A or Film B?")
    assert "film a" in linked and "film b" in linked
    # Generic bare node 'film' must not be linked
    assert "film" not in linked
    assert len(linked) == 2


def test_traversal_provenance_and_caps():
    kg = KnowledgeGraph(_sample_rows())
    starts = kg.link_entities("Which film has the director born later, Film A or Film B?")
    triples = kg.traverse(starts, k_hops=2, max_neighbors_per_node=40, max_triples=200)
    docs = {t["source_doc_id"] for t in triples}
    # 1-hop movie->director and 2-hop director->birth/citizenship docs
    assert {"p00001", "p00004", "p00002", "p00003", "p00005"}.issubset(docs), docs
    assert any(t["hop"] == 2 for t in triples)
    rels = {(t["subject"], t["relation"], t["object"]) for t in triples}
    assert ("Alice Smith", "date of birth", "1 May 1970") in rels

    # Traversal cap must hold
    capped = kg.traverse(starts, k_hops=2, max_neighbors_per_node=1, max_triples=2)
    assert len(capped) <= 2

    # 1-hop stops at directors
    one_hop = kg.traverse(starts, k_hops=1)
    assert all(t["hop"] == 1 for t in one_hop)
    assert not any(t["relation"] == "date of birth" for t in one_hop)

    ranked = kg.rank_docs(triples, max_docs=10)
    assert set(ranked[:5]) == {"p00001", "p00004", "p00002", "p00003", "p00005"}
    assert kg.verbalize(triples[0]).endswith(f"[{triples[0]['source_doc_id']}]")


def test_shared_budget_packing():
    def count_tokens(text):
        return len(text.split())

    passages = [
        {"doc_id": "p1", "title": "Doc 1", "text": "word " * 20},
        {"doc_id": "p2", "title": "Doc 2", "text": "word " * 20},
        {"doc_id": "p3", "title": "Doc 3", "text": "word " * 20},
    ]
    statements = [(f"Subj {i} — relation — Obj {i} [p{i:05d}]", f"p{i:05d}") for i in range(1, 20)]
    packed = pack_graph_context(statements, passages, count_tokens, max_tokens=60,
                                max_statements=40, max_fact_tokens=30)
    combined = packed["facts_text"] + "\n\n" + packed["passages_text"]
    assert packed["used_tokens"] <= 60
    assert count_tokens(combined) <= 60
    assert packed["included_statement_count"] > 0
    assert packed["included_statement_docs"]
    assert packed["included_passage_ids"]
    assert "p1" in packed["included_passage_ids"]
    # both statements and passages present under shared budget
    assert packed["facts_text"] and packed["passages_text"]


def test_rrf_fuse_lists():
    dense = ["d0", "d1", "d2"]
    bm25 = ["d1", "d0", "d3"]
    graph = ["g0", "d0"]
    fused = rrf_fuse_lists([dense, bm25, graph], k=4, rrf_k=60)
    assert len(fused) == 4
    assert len(set(fused)) == 4
    assert fused[0] in {"d0", "d1"}
    assert "g0" in fused


def test_extraction_parser_validation_grounding():
    raw = ('<think>some reasoning</think>\n```json\n'
           '{"triples": ['
           '{"subject": "Film A", "relation": "director", "object": "Alice Smith"},'
           '{"subject": "Film A", "relation": "unknown rel", "object": "X"},'
           '{"subject": "", "relation": "director", "object": "Y"}'
           ']}\n```')
    payload = parse_json_payload(raw)
    allowed = ["director", "date of birth", "country of citizenship"]
    valid, invalid = validate_triples_payload(payload, allowed)
    assert len(valid) == 1 and valid[0]["relation"] == "director"
    assert len(invalid) == 2

    # malformed output should raise on parse
    try:
        parse_json_payload("not json at all")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    # groundedness filter keeps object found in passage text, drops hallucinated object
    passage = "Film A is a 2001 film directed by Alice Smith."
    triples = [
        {"subject": "Film A", "relation": "director", "object": "Alice Smith"},
        {"subject": "Film A", "relation": "director", "object": "Bob Jones"},
        {"subject": "Film A", "relation": "date of birth", "object": "1 May 1970"},
    ]
    kept, removed = apply_groundedness_filter(triples, passage)
    assert len(kept) == 1 and kept[0]["object"] == "Alice Smith"
    assert len(removed) == 2


if __name__ == "__main__":
    test_normalize_entity()
    test_graph_build_and_linking()
    test_traversal_provenance_and_caps()
    test_shared_budget_packing()
    test_rrf_fuse_lists()
    test_extraction_parser_validation_grounding()
    print("ALL PHASE 3 TESTS PASSED SUCCESSFULLY!")
