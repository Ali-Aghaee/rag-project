"""Scores 'retrieved' lists with MY metrics; compare the table with score.py output."""
import argparse, collections, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from dense import read_jsonl
from metrics import all_metrics, mean_metrics

ap = argparse.ArgumentParser()
ap.add_argument("pred"); ap.add_argument("--pack", required=True)
a = ap.parse_args()
gold = {l["qid"]: l for l in read_jsonl(f"{a.pack}/labels_dev.jsonl")}
rows, by_type = [], collections.defaultdict(list)
for p in read_jsonl(a.pred):
    m = all_metrics(p["retrieved"], gold[p["qid"]]["gold_doc_ids"])
    rows.append(m); by_type[gold[p["qid"]]["type"]].append(m)

def show(n, r):
    print(n, len(r), {k: round(v, 4) for k, v in mean_metrics(r).items()})

show("ALL", rows)
for t, r in by_type.items():
    show(t, r)
