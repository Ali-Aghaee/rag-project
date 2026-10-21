"""Mechanism core B: exact dense retrieval with a document mask (applied BEFORE top-k)."""
import json
import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge-v1.5


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class DenseIndex:
    def __init__(self, doc_ids, emb, model, query_prefix=QUERY_PREFIX):
        assert emb.shape[0] == len(doc_ids)
        self.doc_ids = list(doc_ids)
        self.id2idx = {d: i for i, d in enumerate(self.doc_ids)}
        self.emb = emb.astype(np.float32)
        self.model = model
        self.query_prefix = query_prefix

    def embed_query(self, query):
        v = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        return v / (np.linalg.norm(v) + 1e-12)

    def search_vec(self, qv, k, exclude_ids=frozenset()):
        scores = self.emb @ qv                      # exact cosine vs ALL passages (L2-normalised)
        for d in exclude_ids:                       # mask BEFORE top-k
            if d in self.id2idx:
                scores[self.id2idx[d]] = -np.inf
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [self.doc_ids[i] for i in top if np.isfinite(scores[i])]

    def dense_search(self, query, k, exclude_ids=frozenset()):
        return self.search_vec(self.embed_query(query), k, exclude_ids)

    def build_or_load(corpus, model_name="BAAI/bge-small-en-v1.5", cache="emb_bge_small.npy", batch_size=64): 
        device = "cuda:1" if torch.cuda.device_count() > 1 else "cpu"   # keep GPU 0 free for vLLM
        model = SentenceTransformer(model_name, device=device)
        model.max_seq_length = 512
        doc_ids = [p["doc_id"] for p in corpus]
        if os.path.exists(cache):
            emb = np.load(cache)
            assert emb.shape == (len(corpus), model.get_sentence_embedding_dimension()), \
                f"stale cache {cache}: delete it and rerun"
        else:
            texts = [f'{p["title"]}. {p["text"]}' for p in corpus]
            emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
            np.save(cache, emb)
        return DenseIndex(doc_ids, emb, model)

