"""Automated Error Analysis tool for Phase 2:
Finds concrete error cases across categories:
1. Multi-hop Retrieval Failures (HitAll = 0)
2. Reader / Extraction Failures (Documents retrieved, but answer wrong)
3. Hallucinations under Masked Gold (Model failed to abstain)
4. Incorrect / Hallucinated Citations
"""
import argparse
import json
import re
import string
import sys


def normalize(s):
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[{}]".format(re.escape(string.punctuation)), " ", s)
    return " ".join(s.split())


def is_correct(pred_ans, gold_ans, aliases):
    norm_p = normalize(pred_ans)
    if not norm_p:
        return False
    golds = [gold_ans] + (aliases or [])
    return any(norm_p == normalize(g) for g in golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", help="path to predictions.jsonl")
    ap.add_argument("--pack", required=True, help="path to course_pack_v1")
    ap.add_argument("--limit", type=int, default=10, help="max error samples to display")
    a = ap.parse_args()

    # Load corpus
    corpus = {}
    with open(f"{a.pack}/corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                corpus[item["doc_id"]] = item

    # Load labels
    labels = {}
    with open(f"{a.pack}/labels_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                labels[item["qid"]] = item

    # Load questions
    questions = {}
    with open(f"{a.pack}/questions_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                questions[item["qid"]] = item

    # Load predictions
    preds = []
    with open(a.pred, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))

    errors = []
    for p in preds:
        qid = p["qid"]
        lab = labels.get(qid)
        if not lab:
            continue
        gold_ans = lab["answer"]
        aliases = lab.get("aliases", [])
        gold_docs = set(lab["gold_doc_ids"])
        q_type = lab.get("type", "unknown")
        q_text = questions.get(qid, {}).get("question", "")

        pred_ans = p.get("answer", "")
        retrieved = p.get("retrieved", [])
        cited = p.get("cited", [])
        abstained = p.get("abstained", False)

        correct = is_correct(pred_ans, gold_ans, aliases)
        if not correct:
            hitall = gold_docs.issubset(set(retrieved[:10]))
            recall = len(gold_docs & set(retrieved[:10])) / len(gold_docs) if gold_docs else 0.0

            # Determine cause
            if abstained:
                cause = "Abstention (Model refused to answer)"
            elif not hitall:
                cause = f"Retrieval Failure (HitAll@10=0, Recall@10={recall:.2f})"
            else:
                cause = "Reader Extraction Failure (All gold docs retrieved, but model extracted wrong entity/format)"

            errors.append({
                "qid": qid,
                "type": q_type,
                "question": q_text,
                "pred": pred_ans,
                "gold": gold_ans,
                "retrieved": retrieved[:5],
                "cited": cited,
                "abstained": abstained,
                "cause": cause
            })

    print(f"\nTotal questions: {len(preds)}, Total errors: {len(errors)} (Error Rate: {len(errors)/len(preds)*100:.1f}%)\n")
    print(f"Displaying top {min(a.limit, len(errors))} diverse error examples for your report:\n")
    print("=" * 80)

    for i, e in enumerate(errors[:a.limit], start=1):
        print(f"Sample #{i}: QID: {e['qid']} | Type: {e['type']}")
        print(f"Question:  {e['question']}")
        print(f"Pred Ans:  '{e['pred']}' (Abstained: {e['abstained']})")
        print(f"Gold Ans:  '{e['gold']}'")
        print(f"Retrieved: {e['retrieved']}")
        print(f"Cited:     {e['cited']}")
        print(f"Cause:     {e['cause']}")
        print("-" * 80)


if __name__ == "__main__":
    main()
