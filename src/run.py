"""Runs one Phase-1 system -> predictions.jsonl + run_config.yaml.
python src/run.py --system {closed_book,oracle,dense} --split {dev,hidden} --pack PACK --config configs/base.yaml
"""
import argparse, datetime, json, os, sys
import yaml
sys.path.insert(0, os.path.dirname(__file__))
from dense import read_jsonl, build_or_load
from llm import LLM


def build_context(passages, llm, budget):
    parts, used = [], 0
    for p in passages:
        t = f'[{p["title"]}] {p["text"]}'
        n = llm.count_tokens(t)
        if used + n > budget:
            ids = llm.tok.encode(t, add_special_tokens=False)[: max(0, budget - used)]
            if ids:
                parts.append(llm.tok.decode(ids))
            break
        parts.append(t)
        used += n
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["closed_book", "oracle", "dense"])
    ap.add_argument("--split", required=True, choices=["dev", "hidden"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug on first N questions (do NOT submit)")
    a = ap.parse_args()
    if a.limit and not a.out:
        a.out = f"runs/debug/{a.system}"
    if a.system == "oracle" and a.split != "dev":
        sys.exit("oracle only runs on dev")
    cfg = yaml.safe_load(open(a.config))
    out_dir = a.out or f"runs/{a.split}/{a.system}"
    os.makedirs(out_dir, exist_ok=True)

    corpus = read_jsonl(f"{a.pack}/corpus.jsonl")
    by_id = {p["doc_id"]: p for p in corpus}
    qs = read_jsonl(f"{a.pack}/questions_{a.split}.jsonl")[: a.limit]
    labels = {l["qid"]: l for l in read_jsonl(f"{a.pack}/labels_dev.jsonl")} if a.split == "dev" else {}

    k, budget = cfg["retrieval"]["k"], cfg["max_context_tokens"]
    index = build_or_load(corpus, cfg["embedder"], cfg["emb_cache"]) if a.system == "dense" else None
    llm = LLM(cfg["llm"]["name"], cfg["llm"].get("backend", "vllm"), cfg.get("max_model_len", 8192),
              cfg["llm"].get("quantization", "awq"), cfg["llm"].get("tp", 1))
    prompt_file = "prompts/closed_book.txt" if a.system == "closed_book" else "prompts/strict.txt"
    template = open(prompt_file, encoding="utf-8").read()
    
    

    prompts, retrieved = [], []
    n_trunc = 0
    for q in qs:
        if a.system == "closed_book":
            ids, ret = [], []
        elif a.system == "oracle":
            ids = ret = labels[q["qid"]]["gold_doc_ids"]
        else:
            ret = index.dense_search(q["question"], max(10, k))
            ids = ret[:k]
        if a.system != "closed_book":
            tot = sum(llm.count_tokens(f'[{by_id[i]["title"]}] {by_id[i]["text"]}') for i in ids)
            n_trunc += tot > budget
        ctx = build_context([by_id[i] for i in ids], llm, budget)
        if a.system == "closed_book":
            prompts.append(template.format(question=q["question"]))
        else:
            prompts.append(template.format(context=ctx, question=q["question"]))
        retrieved.append(list(ret))
    print("contexts truncated:", n_trunc, "/", len(qs))
    answers = llm.generate(prompts, max_tokens=cfg.get("max_new_tokens", 32))
    with open(f"{out_dir}/predictions.jsonl", "w", encoding="utf-8") as f:
        for q, ans, ret in zip(qs, answers, retrieved):
            f.write(json.dumps({"qid": q["qid"], "answer": ans, "retrieved": ret}, ensure_ascii=False) + "\n")

    rc = {"system_name": a.system, "phase": 1, "split": a.split,
          "description": {"closed_book": "no retrieval, strict short-answer prompt",
                          "oracle": "gold passages in context, strict short-answer prompt",
                          "dense": f"{cfg['embedder']} exact dense retrieval, top-{k} in context"}[a.system],
          "models": {"llm": {"name": cfg["llm"]["name"], "where": cfg["where"], "temperature": 0},
                     "embedder": cfg["embedder"], "reranker": None},
          "settings": {"retrieval": {"unit": "passage", "k": k if a.system == "dense" else 0},
                       "max_context_tokens": budget, "prompt_file": prompt_file, "thinking": False},
          "command": " ".join(["python"] + sys.argv),
          "date": datetime.date.today().isoformat()}
    yaml.safe_dump(rc, open(f"{out_dir}/run_config.yaml", "w"), sort_keys=False, allow_unicode=True)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
