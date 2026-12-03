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

Requires Linux with an NVIDIA GPU (a 16 GB T4 is enough) and Python 3.10+.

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

## License

MIT (see `LICENSE`). Built on [Qwen3](https://huggingface.co/Qwen/Qwen3-8B-AWQ), [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5), and [vLLM](https://github.com/vllm-project/vllm).
