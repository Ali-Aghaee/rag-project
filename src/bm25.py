"""Mechanism Core A (Part 1): hand-written BM25 algorithm with document mask."""
import math
import re
from collections import Counter, defaultdict
import numpy as np

# Simple standard English stop words
STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
})


def tokenize(text, remove_stopwords=True):
    """Lowercases, extracts word tokens, optionally removes stopwords."""
    words = re.findall(r"\w+", text.lower())
    if remove_stopwords:
        filtered = [w for w in words if w not in STOPWORDS]
        return filtered if filtered else words  # fallback if all were stopwords
    return words


class BM25Index:
    def __init__(self, corpus, k1=1.5, b=0.75, remove_stopwords=True):
        """
        corpus: list of dicts with 'doc_id', 'title', 'text'
        """
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.doc_ids = [p["doc_id"] for p in corpus]
        self.id2idx = {d: i for i, d in enumerate(self.doc_ids)}
        self.N = len(corpus)

        # Tokenize all documents
        self.doc_lens = np.empty(self.N, dtype=np.float32)
        self.inverted_index = defaultdict(list)  # term -> list of (doc_idx, tf)
        doc_freqs = Counter()

        for idx, p in enumerate(corpus):
            # Include title and text for complete lexical matching
            full_text = f'{p.get("title", "")}. {p.get("text", "")}'
            tokens = tokenize(full_text, remove_stopwords=self.remove_stopwords)
            self.doc_lens[idx] = len(tokens)
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                self.inverted_index[term].append((idx, tf))
                doc_freqs[term] += 1

        self.avgdl = float(np.mean(self.doc_lens)) if self.N > 0 else 1.0

        # Precompute positive IDF for all vocabulary terms
        # idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
        self.idf = {}
        for term, df in doc_freqs.items():
            self.idf[term] = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def get_scores(self, query, exclude_ids=frozenset()):
        """Computes BM25 score for all documents against query, with mask applied BEFORE top-k."""
        q_tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        scores = np.zeros(self.N, dtype=np.float32)

        for t in q_tokens:
            if t not in self.inverted_index:
                continue
            idf_val = self.idf[t]
            for doc_idx, tf in self.inverted_index[t]:
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[doc_idx] / self.avgdl))
                scores[doc_idx] += idf_val * (tf * (self.k1 + 1.0)) / denom

        # Document mask BEFORE top-k
        for d in exclude_ids:
            if d in self.id2idx:
                scores[self.id2idx[d]] = -np.inf

        return scores

    def bm25_search(self, query, k, exclude_ids=frozenset()):
        """Returns top-k ranked doc_ids using exact BM25 scores and deterministic tie-breaking."""
        scores = self.get_scores(query, exclude_ids=exclude_ids)
        k = min(k, len(scores))
        if k <= 0:
            return []

        # Find top k candidates
        top_candidates = np.argpartition(-scores, k - 1)[:k]
        # Deterministic sort: descending by score, ascending by doc_id on ties
        top_sorted = sorted(top_candidates, key=lambda idx: (-scores[idx], self.doc_ids[idx]))

        return [self.doc_ids[i] for i in top_sorted if np.isfinite(scores[i])]
