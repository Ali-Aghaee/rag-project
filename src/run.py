"""Main Pipeline Runner (Phases 2 and 3):
Supports:
  --system hybrid: Hybrid RAG (Dense + BM25 with RRF, attribution, abstention)
  --system granularity: Sentence-level retrieval aggregated via max-pooling
  --system gold_masked: Abstention evaluation with gold documents masked
  --system graph: Phase 3 GraphRAG (KG linking + k-hop traversal + verbalization,
                  fused with Phase 2 Dense+BM25 via RRF)
  --system graph_k1: GraphRAG with 1-hop traversal (ablation)
  --system graph_only: Graph-only retrieval ablation (provenance docs + facts)
"""
import argparse
import datetime
import json
import os
import sys
from collections import defaultdict
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from dense import read_jsonl, build_or_load_dense
from bm25 import BM25Index, tokenize
from rrf import rrf_fuse, rrf_fuse_lists
from packing import pack_context
from llm import LLM, parse_attributed_response
from kg import KnowledgeGraph, pack_graph_context

GRAPH_SYSTEMS = ("graph", "graph_k1", "graph_only")


def build_sentence_bm25(corpus, k1=1.5, b=0.75):
    """Builds a sentence-level BM25 index that maps scores back to doc_id via max-pooling."""
    sentence_records = []
    for p in corpus:
        doc_id = p["doc_id"]
        title = p.get("title", "")
        for s in p.get("sentences", []):
            sentence_records.append({
                "doc_id": doc_id,
                "title": title,
                "text": s
            })
    return BM25Index(sentence_records, k1=k1, b=b)


def search_granularity_bm25(sent_index, query, k, exclude_ids=frozenset()):
    """Scores sentences and performs max-pooling across sentences belonging to the same doc_id."""
    scores = sent_index.get_scores(query)
    doc_max_scores = defaultdict(lambda: -np.inf)
    for idx, s in enumerate(scores):
        doc_id = sent_index.doc_ids[idx]
        if doc_id in exclude_ids:
            continue
        if s > doc_max_scores[doc_id]:
            doc_max_scores[doc_id] = s

    sorted_docs = sorted(doc_max_scores.keys(), key=lambda d: (-doc_max_scores[d], d))
    return sorted_docs[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True,
                    choices=["hybrid", "granularity", "gold_masked", "closed_book", "dense",
                             "graph", "graph_k1", "graph_only"])
    ap.add_argument("--split", required=True, choices=["dev", "hidden"])
    ap.add_argument("--pack", required=True, help="path to course_pack_v1 directory")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="test on first N questions")
    a = ap.parse_args()

    if a.system == "gold_masked" and a.split != "dev":
        sys.exit("gold_masked experiment can only run on dev (gold labels required for masking)")

    cfg = yaml.safe_load(open(a.config))
    out_dir = a.out or f"runs/{a.split}/{a.system}"
    os.makedirs(out_dir, exist_ok=True)

    corpus = read_jsonl(f"{a.pack}/corpus.jsonl")
    by_id = {p["doc_id"]: p for p in corpus}
    qs = read_jsonl(f"{a.pack}/questions_{a.split}.jsonl")[: a.limit]
    labels = {l["qid"]: l for l in read_jsonl(f"{a.pack}/labels_dev.jsonl")} if a.split == "dev" else {}

    print(f"[{a.system.upper()} on {a.split}] Loading models and indices...")
    llm = LLM(cfg["llm"]["name"], cfg["llm"].get("backend", "vllm"), cfg.get("max_model_len", 8192),
              cfg["llm"].get("quantization", "awq"), cfg["llm"].get("tp", 1))

    prompt_template = open("prompts/hybrid_attributed.txt", encoding="utf-8").read()
    if a.system == "closed_book":
        prompt_template = open("prompts/closed_book.txt", encoding="utf-8").read()
    elif a.system in GRAPH_SYSTEMS:
        prompt_template = open("prompts/graph_attributed.txt", encoding="utf-8").read()

    budget = cfg.get("max_context_tokens", 1800)
    top_k_ctx = cfg["retrieval"]["k"]
    k_retrieved = max(10, cfg["rrf"].get("k_retrieved", 10))
    rrf_k = cfg["rrf"].get("rrf_k", 60)
    dense_k = cfg["rrf"].get("dense_k", 25)
    bm25_k = cfg["rrf"].get("bm25_k", 25)

    graph_cfg = cfg.get("graph", {}) if isinstance(cfg.get("graph", {}), dict) else {}
    kg = None
    if a.system in GRAPH_SYSTEMS:
        kg_path = graph_cfg.get("path", "silver_kg.jsonl")
        print(f"Loading knowledge graph from {kg_path} ...")
        kg = KnowledgeGraph.from_jsonl(kg_path)
        print("KG stats:", kg.stats())

    # Build or load indices
    dense_index = None
    bm25_index = None
    sent_bm25_index = None

    if a.system in ("hybrid", "gold_masked", "dense") or a.system in GRAPH_SYSTEMS:
        dense_index = build_or_load_dense(corpus, cfg["embedder"], cfg["emb_cache"])
    if a.system in ("hybrid", "gold_masked") or a.system in GRAPH_SYSTEMS:
        bm25_index = BM25Index(corpus, k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"],
                               remove_stopwords=cfg["bm25"].get("remove_stopwords", True))
    if a.system == "granularity":
        dense_index = build_or_load_dense(corpus, cfg["embedder"], cfg["emb_cache"])
        sent_bm25_index = build_sentence_bm25(corpus, k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"])

    prompts = []
    retrieved_list = []
    included_ids_list = []
    graph_traces = []

    print(f"Retrieving and packing context for {len(qs)} queries...")
    for q in qs:
        qid = q["qid"]
        q_text = q["question"]

        exclude_ids = frozenset()
        if a.system == "gold_masked":
            exclude_ids = frozenset(labels[qid]["gold_doc_ids"])

        if a.system == "closed_book":
            ret = []
            ctx = ""
            included = []
            prompt = prompt_template.format(question=q_text)
        elif a.system == "dense":
            ret = dense_index.dense_search(q_text, k_retrieved, exclude_ids=exclude_ids)
            ctx_docs = [by_id[i] for i in ret[:top_k_ctx] if i in by_id]
            ctx, included = pack_context(ctx_docs, llm.count_tokens, max_tokens=budget)
            prompt = prompt_template.format(context=ctx, question=q_text)
        elif a.system == "granularity":
            d_ranked = dense_index.dense_search(q_text, dense_k, exclude_ids=exclude_ids)
            b_ranked = search_granularity_bm25(sent_bm25_index, q_text, bm25_k, exclude_ids=exclude_ids)
            ret = rrf_fuse(d_ranked, b_ranked, k=k_retrieved, rrf_k=rrf_k)
            ctx_docs = [by_id[i] for i in ret[:top_k_ctx] if i in by_id]
            ctx, included = pack_context(ctx_docs, llm.count_tokens, max_tokens=budget)
            prompt = prompt_template.format(context=ctx, question=q_text)
        elif a.system in GRAPH_SYSTEMS:
            k_hops = 1 if a.system == "graph_k1" else int(graph_cfg.get("k_hops", 2))
            linked = kg.link_entities(q_text)
            triples = kg.traverse(
                linked,
                k_hops=k_hops,
                max_neighbors_per_node=int(graph_cfg.get("max_neighbors_per_node", 40)),
                max_triples=int(graph_cfg.get("max_triples", 200)),
            )
            graph_docs = [d for d in kg.rank_docs(triples, max_docs=graph_cfg.get("graph_doc_k", 50))
                          if d in by_id]

            d_ranked = dense_index.dense_search(q_text, dense_k, exclude_ids=exclude_ids)
            b_ranked = bm25_index.bm25_search(q_text, bm25_k, exclude_ids=exclude_ids)

            if a.system == "graph_only":
                fallback = rrf_fuse(d_ranked, b_ranked, k=k_retrieved, rrf_k=rrf_k)
                ret = []
                seen_ret = set()
                for d in graph_docs + fallback:
                    if d not in seen_ret:
                        seen_ret.add(d)
                        ret.append(d)
                    if len(ret) >= k_retrieved:
                        break
            else:
                ret = rrf_fuse_lists([d_ranked, b_ranked, graph_docs], k=k_retrieved, rrf_k=rrf_k)
                if len(ret) < k_retrieved:
                    for d in rrf_fuse(d_ranked, b_ranked, k=k_retrieved * 2, rrf_k=rrf_k):
                        if d not in ret:
                            ret.append(d)
                        if len(ret) >= k_retrieved:
                            break

            ctx_candidates = int(graph_cfg.get("context_candidates", 15))
            ctx_docs = [by_id[i] for i in ret[:ctx_candidates] if i in by_id]
            statements = [(kg.verbalize(t), t["source_doc_id"]) for t in triples]
            packed = pack_graph_context(
                statements,
                ctx_docs,
                llm.count_tokens,
                max_tokens=budget,
                max_statements=int(graph_cfg.get("max_statements", 40)),
                max_fact_tokens=int(graph_cfg.get("max_fact_tokens", 600)),
            )
            facts_text = packed["facts_text"]
            ctx = packed["passages_text"]
            included = list(dict.fromkeys(
                list(packed["included_statement_docs"]) + list(packed["included_passage_ids"])
            ))
            prompt = prompt_template.format(
                facts=facts_text if facts_text else "(none)",
                context=ctx if ctx else "(none)",
                question=q_text,
            )
            graph_traces.append({
                "qid": qid,
                "question": q_text,
                "linked_entities": linked,
                "k_hops": k_hops,
                "num_triples": len(triples),
                "graph_docs": graph_docs,
                "retrieved": ret,
                "included_ids": included,
                "included_passage_ids": packed["included_passage_ids"],
                "facts_in_context": packed["facts_text"].split("\n") if packed["facts_text"] else [],
                "used_context_tokens": packed["used_tokens"],
            })
        else:  # hybrid or gold_masked
            d_ranked = dense_index.dense_search(q_text, dense_k, exclude_ids=exclude_ids)
            b_ranked = bm25_index.bm25_search(q_text, bm25_k, exclude_ids=exclude_ids)
            ret = rrf_fuse(d_ranked, b_ranked, k=k_retrieved, rrf_k=rrf_k)
            ctx_docs = [by_id[i] for i in ret[:top_k_ctx] if i in by_id]
            ctx, included = pack_context(ctx_docs, llm.count_tokens, max_tokens=budget)
            prompt = prompt_template.format(context=ctx, question=q_text)

        prompts.append(prompt)
        retrieved_list.append(ret)
        included_ids_list.append(included)

    print("Generating answers with LLM...")
    raw_outputs = llm.generate(prompts, max_tokens=cfg.get("max_new_tokens", 64))

    preds = []
    for q, raw_out, ret, inc in zip(qs, raw_outputs, retrieved_list, included_ids_list):
        if a.system == "closed_book":
            from llm import clean_answer
            preds.append({
                "qid": q["qid"],
                "answer": clean_answer(raw_out),
                "retrieved": ret
            })
        else:
            parsed = parse_attributed_response(raw_out, valid_context_ids=inc)
            record = {
                "qid": q["qid"],
                "answer": parsed["answer"],
                "retrieved": ret,
                "cited": parsed["cited"],
                "abstained": parsed["abstained"]
            }
            preds.append(record)

    pred_path = f"{out_dir}/predictions.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    if a.system in GRAPH_SYSTEMS:
        trace_path = f"{out_dir}/graph_trace.jsonl"
        with open(trace_path, "w", encoding="utf-8") as f:
            for tr in graph_traces:
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")
        print(f"Wrote graph traces to {trace_path}")

    desc_map = {
        "hybrid": f"Hybrid RAG (bge-small + BM25 RRF k={rrf_k}), top-{top_k_ctx} context, attribution and abstention",
        "granularity": "Sentence-level BM25 max-pooled + bge-small RRF hybrid",
        "gold_masked": "Gold passages masked abstention evaluation on dev split",
        "closed_book": "No retrieval baseline",
        "dense": "Dense RAG baseline",
        "graph": (f"Phase 3 GraphRAG: KG entity linking + {graph_cfg.get('k_hops', 2)}-hop BFS "
                  f"with provenance, verbalized facts packed with passages under {budget} tokens, "
                  f"RRF fusion of dense/BM25/graph docs"),
        "graph_k1": ("Phase 3 GraphRAG ablation: 1-hop BFS traversal fused with dense+BM25 via RRF"),
        "graph_only": ("Phase 3 GraphRAG ablation: graph provenance docs + verbalized facts only"),
    }

    if a.system in GRAPH_SYSTEMS:
        rc = {
            "system_name": f"phase3_{a.system}",
            "phase": 3,
            "split": a.split,
            "description": desc_map.get(a.system, a.system),
            "models": {
                "llm": {"name": cfg["llm"]["name"], "where": cfg["where"], "temperature": 0},
                "embedder": cfg["embedder"],
                "reranker": None
            },
            "settings": {
                "retrieval": {
                    "unit": "passage",
                    "k": top_k_ctx,
                    "k_retrieved": k_retrieved,
                    "dense_k": dense_k,
                    "bm25_k": bm25_k,
                    "rrf_k": rrf_k
                },
                "graph": {
                    "silver_kg": graph_cfg.get("path", "silver_kg.jsonl"),
                    "k_hops": 1 if a.system == "graph_k1" else graph_cfg.get("k_hops", 2),
                    "max_neighbors_per_node": graph_cfg.get("max_neighbors_per_node", 40),
                    "max_triples": graph_cfg.get("max_triples", 200),
                    "graph_doc_k": graph_cfg.get("graph_doc_k", 50),
                    "context_candidates": graph_cfg.get("context_candidates", 15),
                    "max_statements": graph_cfg.get("max_statements", 40),
                    "max_fact_tokens": graph_cfg.get("max_fact_tokens", 600),
                    "fusion": "graph_only" if a.system == "graph_only" else "rrf_3way_dense_bm25_graph",
                },
                "max_context_tokens": budget,
                "prompt_file": "prompts/graph_attributed.txt",
                "thinking": False
            },
            "command": " ".join(["python"] + sys.argv),
            "date": datetime.date.today().isoformat()
        }
    else:
        rc = {
            "system_name": f"phase2_{a.system}",
            "phase": 2,
            "split": a.split,
            "description": desc_map.get(a.system, a.system),
            "models": {
                "llm": {"name": cfg["llm"]["name"], "where": cfg["where"], "temperature": 0},
                "embedder": cfg["embedder"],
                "reranker": None
            },
            "settings": {
                "retrieval": {
                    "unit": "sentence" if a.system == "granularity" else "passage",
                    "k": top_k_ctx if a.system != "closed_book" else 0,
                    "dense_k": dense_k,
                    "bm25_k": bm25_k,
                    "rrf_k": rrf_k
                },
                "max_context_tokens": budget,
                "prompt_file": "prompts/hybrid_attributed.txt" if a.system != "closed_book" else "prompts/closed_book.txt",
                "thinking": False,
                "gold_masked": a.system == "gold_masked"
            },
            "command": " ".join(["python"] + sys.argv),
            "date": datetime.date.today().isoformat()
        }

    rc_path = f"{out_dir}/run_config.yaml"
    with open(rc_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(rc, f, sort_keys=False, allow_unicode=True)

    print(f"Successfully wrote {len(preds)} predictions to {pred_path}")
    print(f"Saved run configuration to {rc_path}")


if __name__ == "__main__":
    main()
