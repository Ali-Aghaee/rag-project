import math, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from metrics import *
from dense import DenseIndex


def test_metrics():
    r, g = ["a", "x", "b", "y"], ["a", "b"]
    assert recall_at_k(r, g, 2) == 0.5 and recall_at_k(r, g, 5) == 1.0
    assert hitall_at_k(r, g, 2) == 0 and hitall_at_k(r, g, 3) == 1
    assert mrr(["x", "b"], g) == 0.5 and mrr(["x"], g) == 0
    dcg = 1 + 1 / math.log2(4)
    assert abs(ndcg_at_k(r, g, 10) - dcg / (1 + 1 / math.log2(3))) < 1e-9
    assert ndcg_at_k(["a", "b"], g, 10) == 1.0


class Dummy:
    def encode(self, xs, normalize_embeddings=True):
        return np.array([[1.0, 0.0]] * len(xs))


def test_mask_before_topk():
    emb = np.array([[1, 0], [0.9, 0.436], [0, 1], [-1, 0]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx = DenseIndex(["d0", "d1", "d2", "d3"], emb, Dummy(), query_prefix="")
    assert idx.dense_search("q", 2) == ["d0", "d1"]
    assert idx.dense_search("q", 2, exclude_ids={"d0"}) == ["d1", "d2"]
    assert len(idx.dense_search("q", 10, exclude_ids={"d0", "d1"})) == 2


if __name__ == "__main__":
    test_metrics(); test_mask_before_topk(); print("all tests passed")
