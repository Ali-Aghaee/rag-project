"""Scores 'retrieved' lists with MY metrics and asserts every per-question value equals score.py."""
import argparse, collections, os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # score.py lives in the repo root
from dense import read_jsonl
from metrics import all_metrics, mean_metrics
from score import per_question

ap = argparse.ArgumentParser()
ap.add_argument("pred"); ap.add_argument("--pack", required=True)
a = ap.parse_args()
gold = {l["qid"]: l for l in read_jsonl(f"{a.pack}/labels_dev.jsonl")}
rows, by_type = [], collections.defaultdict(list)
for p in read_jsonl(a.pred):
    lab = gold[p["qid"]]
    m = all_metrics(p["retrieved"], lab["gold_doc_ids"])
    ref = per_question(p, lab)
    for k, v in m.items():
        assert abs(v - ref[k]) < 1e-9, (p["qid"], k, v, ref[k])
    rows.append(m); by_type[lab["type"]].append(m)

def show(name, r):
    print(f"\n{name} (n={len(r)})")
    for k, v in mean_metrics(r).items():
        print(f"  {k:12s} {100 * v:6.1f}")

show("ALL", rows)
for t in sorted(by_type):
    show(f"type: {t}", by_type[t])
print("\nOK: all per-question values match score.py")
