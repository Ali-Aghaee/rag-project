"""Evaluate Phase 3 triple extraction:
- invalid-output / groundedness-filter statistics (from extraction_stats.json)
- Strict Recall and Entity-Pair Recall against dev evidence_triples
- coverage of gold passages in the 200-passage subset
- deterministic random sample for manual precision review
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from kg import normalize_entity  # noqa: E402


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm_triple(s, r, o):
    return normalize_entity(s), normalize_entity(r), normalize_entity(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--triples", default="runs/extraction/kg_triples.jsonl")
    ap.add_argument("--stats", default="runs/extraction/extraction_stats.json")
    ap.add_argument("--silver-kg", default="silver_kg.jsonl")
    ap.add_argument("--out", default="runs/extraction/eval_report.json")
    ap.add_argument("--sample-size", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision-labels", default=None,
                    help="optional JSON mapping sample idx -> 1 (correct) / 0 (incorrect)")
    a = ap.parse_args()

    out_dir = os.path.dirname(a.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    subset = set(line.strip() for line in open(f"{a.pack}/kg_subset_passages.txt", encoding="utf-8")
                 if line.strip())
    labels = read_jsonl(f"{a.pack}/labels_dev.jsonl")
    corpus = {r["doc_id"]: r for r in read_jsonl(f"{a.pack}/corpus.jsonl")}

    extracted = read_jsonl(a.triples)
    extracted_strict = set()
    extracted_pairs = set()
    docs_with_triples = set()
    relation_counts = Counter()
    for row in extracted:
        ns, nr, no = norm_triple(row.get("subject", ""), row.get("relation", ""), row.get("object", ""))
        extracted_strict.add((ns, nr, no))
        extracted_pairs.add((ns, no))
        docs_with_triples.add(row.get("source_doc_id"))
        relation_counts[row.get("relation", "")] += 1

    stats = {}
    if a.stats and os.path.exists(a.stats):
        stats = json.load(open(a.stats, encoding="utf-8"))

    # Silver graph provenance maps (used to determine which dev evidence triples
    # are attested by one of the 200 extraction passages).
    silver_docs = defaultdict(set)
    for row in read_jsonl(a.silver_kg):
        key = norm_triple(row.get("subject", ""), row.get("relation", ""), row.get("object", ""))
        doc = row.get("source_doc_id")
        if doc:
            silver_docs[key].add(doc)

    dev_ev_total = 0
    universe = []
    for lab in labels:
        for s, r, o in lab.get("evidence_triples", []) or []:
            dev_ev_total += 1
            ns, nr, no = norm_triple(s, r, o)
            docs = silver_docs.get((ns, nr, no), set())
            if docs & subset:
                universe.append({
                    "qid": lab.get("qid"),
                    "type": lab.get("type"),
                    "triple": [s, r, o],
                    "norm": [ns, nr, no],
                    "docs_in_subset": sorted(docs & subset),
                })

    strict_hits = []
    pair_hits = []
    matched_docs = set()
    for u in universe:
        ns, nr, no = u["norm"]
        if (ns, nr, no) in extracted_strict:
            strict_hits.append(u)
            matched_docs.update(u["docs_in_subset"])
        if (ns, no) in extracted_pairs:
            pair_hits.append(u)

    gold_docs = set()
    for lab in labels:
        gold_docs.update(lab.get("gold_doc_ids", []) or [])
    gold_docs_subset = gold_docs & subset
    covered_gold_docs = gold_docs_subset & docs_with_triples

    n_uni = len(universe)
    report = {
        "extraction_stats": {
            k: stats.get(k) for k in [
                "passages_processed",
                "triples_before_groundedness_filter",
                "triples_removed_by_groundedness_filter",
                "triples_after_groundedness_filter",
                "groundedness_retention_rate",
                "total_llm_attempts",
                "parse_error_attempts",
                "passages_retried",
                "invalid_triples_in_final_responses",
                "final_status_counts",
                "passages_with_triples_after_filter",
                "passages_without_triples_after_filter",
            ] if k in stats
        },
        "evidence_recall": {
            "dev_evidence_triples_total": dev_ev_total,
            "evaluation_universe_size_subset_attested": n_uni,
            "strict_hits": len(strict_hits),
            "strict_recall": (len(strict_hits) / n_uni) if n_uni else 0.0,
            "entity_pair_hits": len(pair_hits),
            "entity_pair_recall": (len(pair_hits) / n_uni) if n_uni else 0.0,
        },
        "gold_passage_coverage": {
            "gold_docs_in_subset": len(gold_docs_subset),
            "gold_docs_with_extracted_triple": len(covered_gold_docs),
            "coverage": (len(covered_gold_docs) / len(gold_docs_subset)) if gold_docs_subset else 0.0,
            "gold_docs_with_matched_evidence_triple": len(gold_docs_subset & matched_docs),
        },
        "relation_counts": dict(relation_counts.most_common()),
        "triples_file": a.triples,
        "num_extracted_triples": len(extracted),
    }

    # Precision review sample
    rng = random.Random(a.seed)
    sample = rng.sample(extracted, min(a.sample_size, len(extracted))) if extracted else []
    sample_rows = []
    for idx, row in enumerate(sample):
        doc_id = row.get("source_doc_id")
        passage = corpus.get(doc_id, {})
        sample_rows.append({
            "idx": idx,
            "subject": row.get("subject"),
            "relation": row.get("relation"),
            "object": row.get("object"),
            "source_doc_id": doc_id,
            "passage_title": passage.get("title", ""),
            "passage_text": passage.get("text", ""),
        })
    with open(f"{out_dir}/precision_sample.json", "w", encoding="utf-8") as f:
        json.dump(sample_rows, f, ensure_ascii=False, indent=2)

    md_lines = ["# Manual precision review sample", "",
                "Label each row correct (1) or incorrect (0); save a JSON mapping idx -> label.",
                "", "| idx | doc | triple | passage excerpt | correct? |", "|---:|---|---|---|---|"]
    for row in sample_rows:
        excerpt = row["passage_text"].replace("|", "\\|").replace("\n", " ")
        if len(excerpt) > 600:
            excerpt = excerpt[:600] + "..."
        triple = f"{row['subject']} | {row['relation']} | {row['object']}".replace("|", "\\|")
        md_lines.append(f"| {row['idx']} | {row['source_doc_id']} | {triple} | {excerpt} | |")
    with open(f"{out_dir}/precision_sample.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    if a.precision_labels and os.path.exists(a.precision_labels):
        lbls = json.load(open(a.precision_labels, encoding="utf-8"))
        if isinstance(lbls, dict):
            items = list(lbls.values())
        else:
            items = lbls
        ratings = [x for x in items if x in (0, 1, True, False)]
        if ratings:
            correct = sum(1 for x in ratings if x in (1, True))
            report["manual_precision"] = {
                "rated": len(ratings),
                "correct": correct,
                "precision": correct / len(ratings),
                "labels_file": a.precision_labels,
            }

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    ev = report["evidence_recall"]
    cov = report["gold_passage_coverage"]
    md = [
        "# Phase 3 extraction evaluation",
        "",
        "## Extraction / groundedness filter statistics",
        f"- Passages processed: {report['extraction_stats'].get('passages_processed')}",
        f"- LLM attempts: {report['extraction_stats'].get('total_llm_attempts')} "
        f"(parse-error attempts: {report['extraction_stats'].get('parse_error_attempts')})",
        f"- Passages retried: {report['extraction_stats'].get('passages_retried')}",
        f"- Invalid triples in final responses: {report['extraction_stats'].get('invalid_triples_in_final_responses')}",
        f"- Triples before groundedness filter: {report['extraction_stats'].get('triples_before_groundedness_filter')}",
        f"- Removed by groundedness filter: {report['extraction_stats'].get('triples_removed_by_groundedness_filter')}",
        f"- Triples after filter: {report['extraction_stats'].get('triples_after_groundedness_filter')} "
        f"(retention {report['extraction_stats'].get('groundedness_retention_rate')})",
        "",
        "## Dev evidence-triple recall (subset-attested universe)",
        f"- Dev evidence triples total: {ev['dev_evidence_triples_total']}",
        f"- Evaluation universe (silver provenance in the 200 passages): {ev['evaluation_universe_size_subset_attested']}",
        f"- Strict Recall: {ev['strict_hits']}/{ev['evaluation_universe_size_subset_attested']} = {ev['strict_recall']:.4f}",
        f"- Entity-Pair Recall: {ev['entity_pair_hits']}/{ev['evaluation_universe_size_subset_attested']} = {ev['entity_pair_recall']:.4f}",
        "",
        "## Gold passage coverage",
        f"- Dev gold docs inside the 200 passages: {cov['gold_docs_in_subset']}",
        f"- Covered by >=1 extracted triple: {cov['gold_docs_with_extracted_triple']} ({cov['coverage']:.4f})",
        f"- With >=1 matched evidence triple: {cov['gold_docs_with_matched_evidence_triple']}",
        "",
        f"- Precision review sample written to: {out_dir}/precision_sample.md "
        f"({len(sample_rows)} triples)",
    ]
    if "manual_precision" in report:
        mp = report["manual_precision"]
        md.append(f"- Manual precision ({mp['rated']} rated): {mp['correct']}/{mp['rated']} = {mp['precision']:.4f}")
    with open(f"{out_dir}/eval_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))


if __name__ == "__main__":
    main()
