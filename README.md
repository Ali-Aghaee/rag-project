# Hybrid RAG with Attributed Answers and Abstention

A from-scratch RAG pipeline for **multi-hop question answering**. It fuses dense retrieval and a hand-written BM25 with Reciprocal Rank Fusion (RRF), packs passages into a token-budgeted prompt, and asks a 4-bit LLM (Qwen3-8B-AWQ, vLLM) to answer with **citations** or **abstain** when the evidence is insufficient.

Built for an Advanced NLP course. BM25, RRF, context packing, metrics, and the answer parser are all implemented without retrieval libraries. Runs on a free Kaggle T4.

```mermaid
flowchart LR
    Q[Question] --> D[Dense search<br/>bge-small-en-v1.5]
    Q --> B[BM25]
    D --> F[RRF, k=60]
    B --> F
    F --> P[Context packing<br/>1800 tokens]
    P --> L[Qwen3-8B-AWQ]
    L --> O[Answer + citations<br/>or ABSTAIN]
```

## Systems

Selected with `--system` in `src/run.py`:

| System | Description |
| --- | --- |
| `closed_book` | No retrieval; parametric memory only. |
| `dense` | Dense-only RAG baseline (top-5 passages). |
| `hybrid` | Dense + BM25 via RRF, with citations and abstention. |
| `granularity` | Dense (passage) + sentence-level BM25 (max-pooled to documents), fused with RRF. |
| `gold_masked` | `hybrid` with each question's gold documents masked from both retrievers (dev only), to test abstention. |

Settings (`configs/base.yaml`): temperature 0, BM25 `k1=1.5, b=0.75`, top-25 per retriever, top-5 passages in context.

## Repository structure

```
configs/    model and retrieval settings
prompts/    prompt templates
src/        run.py (pipeline), bm25.py, dense.py, rrf.py, packing.py, llm.py (parser), metrics.py
tests/      unit tests (no GPU needed)
score.py    evaluation script (EM, F1, retrieval metrics, bootstrap CIs)
P2_report.md   full experiment report (in Persian)
```

## Setup

Requires NVIDIA GPU (a 16 GB T4 is enough) and Python 3.10+.

```bash
git clone https://github.com/Ali-Aghaee/rag-project.git
cd rag-project
pip install -r requirements.txt
python tests/test_core.py && python tests/test_core_p2.py   # optional, CPU only
```

**Data:** experiments use a course-provided pack (`course_pack_v1`) that is not included. `--pack` expects `corpus.jsonl`, `questions_{dev,hidden}.jsonl`, and `labels_dev.jsonl`. Set `emb_cache` in `configs/base.yaml` to a writable path.

## Usage

Run from the repository root:

```bash
PACK=/path/to/course_pack_v1

python src/run.py --system hybrid --split dev --pack $PACK
python src/run.py --system gold_masked --split dev --pack $PACK

python score.py runs/dev/hybrid/predictions.jsonl --pack $PACK --split dev \
    --compare phase1_dense_dev_predictions.jsonl
```

Each run writes `predictions.jsonl` and `run_config.yaml` to `runs/<split>/<system>/`.

## Results (dev, 300 questions)

Full tables with 95% bootstrap CIs are in [`P2_report.md`](P2_report.md).

| System | EM / F1 | comparison | bridge_comparison | compositional | inference |
| --- | :---: | :---: | :---: | :---: | :---: |
| Dense baseline | 37.3 / 44.0 | 80.8 | 34.8 | 20.0 | 13.9 |
| Hybrid (RRF) | 33.7 / 38.2 | 69.9 | 43.9 | 15.2 | 5.6 |
| Granularity | 33.7 / 38.3 | 65.8 | 45.5 | 16.0 | 8.3 |

*(per-type columns show EM)*

**Abstention with gold passages masked (hybrid):** 76.3% correctly abstained, 19.0% hallucinated, 4.7% correct by chance.

**Takeaways**
- Hybrid retrieval slightly improves recall, but the overall EM difference vs. dense is not statistically significant.
- The clearest gain is on `bridge_comparison` (EM 34.8 → 43.9 hybrid, 45.5 sentence-level), where exact entity-name matches help BM25.
- Abstention lowers EM on `compositional` and `inference` questions, where evidence is often only implicit.

**Limitations:** single-step retrieval (no reranker or iterative retrieval); keyword-based abstention detection; one greedy run per system.

---

## Phase 3 — Knowledge Graph & GraphRAG

Adds knowledge-triple extraction from the 200 subset passages and a GraphRAG system over the course silver graph (`silver_kg.jsonl`):

| File | Purpose |
| --- | --- |
| `src/kg.py` | KG loading, entity-linking normalization, k-hop traversal with provenance, verbalization, shared-budget context packing |
| `src/extract_triples.py` | LLM JSON triple extraction with validation, retries and groundedness filter |
| `src/evaluate_extraction.py` | Strict/Entity-Pair recall vs dev `evidence_triples`, gold-passage coverage, precision review sample |
| `configs/kg.yaml` | Phase 3 model, retrieval, graph and extraction settings |
| `prompts/triple_extraction.txt`, `prompts/graph_attributed.txt` | Extraction and GraphRAG prompts |
| `tests/test_core_p3.py` | CPU-only unit tests for Phase 3 core mechanisms |
| `kaggle_notebook_p3.py` / `.ipynb` | Kaggle execution notebook (T4 x2, Internet On) |

New runner systems (`--config configs/kg.yaml`):
- `graph`: GraphRAG (entity linking + 2-hop traversal + verbalization, RRF-fused with Phase 2 dense+BM25; graph facts and passages share the 1800-token budget).
- `graph_k1`: 1-hop traversal ablation.
- `graph_only`: graph-only retrieval ablation.

Usage (on Kaggle, with `course_pack_v1` attached):

```bash
python tests/test_core_p3.py
python src/extract_triples.py --pack $PACK --config configs/kg.yaml --out runs/extraction
python src/evaluate_extraction.py --pack $PACK --triples runs/extraction/kg_triples.jsonl \
    --stats runs/extraction/extraction_stats.json --silver-kg silver_kg.jsonl \
    --out runs/extraction/eval_report.json
python src/run.py --system graph --split dev --pack $PACK --config configs/kg.yaml
python score.py runs/dev/graph/predictions.jsonl --pack $PACK --split dev \
    --compare phase2_hybrid_dev_predictions.jsonl
python src/run.py --system graph --split hidden --pack $PACK --config configs/kg.yaml
python score.py runs/hidden/graph/predictions.jsonl --pack $PACK --split hidden --validate-only
```

### Phase 3 results (dev, 300 questions)

Full report with 95% bootstrap CIs and error analysis: [`P3_report.md`](P3_report.md) (PDF in the submission archive).

| System | Recall@10 | HitAll@10 | EM | F1 | CiteP | CiteR | Abstained |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 2 Hybrid | 75.8 | 49.3 | 33.7 | 38.2 | 77.7 | 45.4 | 17.7 |
| GraphRAG k=1 | 76.1 | 49.7 | 38.0 | 44.1 | 84.3 | 53.1 | 11.3 |
| **GraphRAG k=2** | **94.8** | **86.7** | **54.0** | **60.8** | **92.3** | **64.9** | **4.3** |

Paired difference (GraphRAG − Phase 2 Hybrid): HitAll@10 **+37.3** [+32.0, +43.0], EM **+20.3** [+14.3, +26.3], F1 **+22.6** [+16.9, +28.2].
Extraction on 200 passages: 1,434 triples after groundedness filter (131/1,565 removed), Strict Recall 65.5%, Entity-Pair Recall 70.7%, gold-doc coverage 95.1%, manual precision 27/30 (90%).
