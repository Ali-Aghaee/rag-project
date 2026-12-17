"""Phase 3 Core Mechanism A: LLM-based triple extraction with validation and
groundedness filtering.

Reads the 200 passage ids from kg_subset_passages.txt, asks the configured
language model for structured JSON triples, validates them, retries invalid
responses, applies the groundedness filter (normalized object must occur in the
source passage), and writes triples with provenance + extraction statistics.
"""
import argparse
import datetime
import json
import os
import re
import sys
from collections import Counter
from string import Template

import yaml

sys.path.insert(0, os.path.dirname(__file__))
from kg import normalize_plain  # noqa: E402
from llm import LLM  # noqa: E402

DEFAULT_RELATIONS = [
    "director", "performer", "composer", "producer", "writer", "screenwriter",
    "author", "creator", "publication date", "date of birth", "date of death",
    "date of publication", "inception", "country of origin",
    "country of citizenship", "country", "place of birth", "place of death",
    "place of burial", "father", "mother", "child", "spouse", "sibling",
    "grandfather", "grandmother", "occupation", "employer", "educated at",
    "founded by", "award received", "has part", "based on", "publisher",
    "position held", "cause of death", "genre", "language",
]

RELATION_ALIASES = {
    "founded": "founded by",
    "founder": "founded by",
    "founder of": "founded by",
    "award": "award received",
    "awards": "award received",
    "education": "educated at",
    "date founded": "inception",
    "founding date": "inception",
    "date of founding": "inception",
    "disease": "cause of death",
    "died of": "cause of death",
}


def parse_json_payload(raw):
    """Extract and parse the first JSON value from a model response."""
    text = raw or ""
    text = re.sub(r"<think.*?</think\s*>", "", text, flags=re.S | re.I)
    text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("could not parse JSON from model output")


def validate_triples_payload(payload, allowed_relations):
    """Validate a parsed JSON payload. Returns (valid_triples, invalid_items)."""
    allowed = set(" ".join(str(r).lower().split()) for r in allowed_relations)
    if isinstance(payload, dict):
        if "triples" not in payload:
            raise ValueError("JSON object is missing the 'triples' field")
        items = payload["triples"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError("JSON top-level must be an object with 'triples' or a list")
    if not isinstance(items, list):
        raise ValueError("'triples' must be a list")

    valid, invalid = [], []
    for item in items:
        if not isinstance(item, dict):
            invalid.append({"item": item, "reason": "not_a_json_object"})
            continue
        vals = {}
        reason = ""
        for key in ("subject", "relation", "object"):
            v = item.get(key)
            if not isinstance(v, str) or not v.strip():
                reason = f"missing_or_empty_{key}"
                break
            vals[key] = " ".join(v.split())
        if reason:
            invalid.append({"item": item, "reason": reason})
            continue
        rel = " ".join(vals["relation"].lower().split())
        rel = RELATION_ALIASES.get(rel, rel)
        if rel not in allowed:
            invalid.append({"item": item, "reason": f"unknown_relation:{rel}"})
            continue
        valid.append({"subject": vals["subject"], "relation": rel, "object": vals["object"]})
    return valid, invalid


def apply_groundedness_filter(triples, passage_text):
    """Keep triples whose normalized object appears verbatim in the passage text."""
    pnorm = normalize_plain(passage_text)
    padded = f" {pnorm} "
    kept, removed = [], []
    for t in triples:
        onorm = normalize_plain(t.get("object", ""))
        if onorm and f" {onorm} " in padded:
            kept.append(t)
        else:
            removed.append({
                "subject": t.get("subject"),
                "relation": t.get("relation"),
                "object": t.get("object"),
                "reason": "normalized object not found in passage text",
            })
    return kept, removed


def build_prompt(template, doc_id, title, text, relations, retry_error=None):
    retry_note = ""
    if retry_error:
        retry_note = (
            f"\n\nPrevious response was invalid ({retry_error}). "
            "Return only the JSON object described above."
        )
    return Template(template).safe_substitute(
        doc_id=doc_id,
        title=title,
        text=text,
        relations=", ".join(relations),
        retry_note=retry_note,
    )


def generate_in_batches(llm, prompts, max_tokens, batch_size):
    outs = []
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        print(f"  generating batch {i // batch_size + 1}/{n_batches} ({len(batch)} prompts) ...", flush=True)
        outs.extend(llm.generate(batch, max_tokens=max_tokens))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="path to course_pack_v1 directory")
    ap.add_argument("--config", default="configs/kg.yaml")
    ap.add_argument("--out", default="runs/extraction")
    ap.add_argument("--limit", type=int, default=None, help="debug: only first N subset passages")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cfg = yaml.safe_load(open(a.config))
    ext_cfg = cfg.get("extraction", {})
    relations = ext_cfg.get("relations") or DEFAULT_RELATIONS
    prompt_template = open(ext_cfg.get("prompt_file", "prompts/triple_extraction.txt"),
                           encoding="utf-8").read()
    max_new_tokens = int(ext_cfg.get("max_new_tokens", 1024))
    max_retries = int(ext_cfg.get("max_retries", 2))
    batch_size = int(ext_cfg.get("batch_size", 20))

    corpus = {}
    with open(f"{a.pack}/corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                corpus[item["doc_id"]] = item

    subset_ids = [line.strip() for line in open(f"{a.pack}/kg_subset_passages.txt", encoding="utf-8")
                  if line.strip()]
    if a.limit is not None:
        subset_ids = subset_ids[:a.limit]
    missing = [d for d in subset_ids if d not in corpus]
    if missing:
        sys.exit(f"subset passage ids missing from corpus: {missing[:5]}")

    print(f"[EXTRACTION] Loading LLM {cfg['llm']['name']} ...")
    llm = LLM(cfg["llm"]["name"], cfg["llm"].get("backend", "vllm"),
              cfg.get("max_model_len", 8192), cfg["llm"].get("quantization", "awq"),
              cfg["llm"].get("tp", 1))

    logs = {}
    for doc_id in subset_ids:
        logs[doc_id] = {
            "doc_id": doc_id,
            "attempts": 0,
            "retried": False,
            "attempt_logs": [],
            "parse_errors": [],
            "final_status": None,
            "final_valid": [],
            "final_invalid_items": [],
        }

    pending = list(subset_ids)
    round_idx = 0
    while pending and round_idx <= max_retries:
        round_idx += 1
        prompts = []
        for doc_id in pending:
            rec = logs[doc_id]
            last_err = rec["parse_errors"][-1] if rec["parse_errors"] else rec.get("last_attempt_error")
            p = corpus[doc_id]
            prompts.append(build_prompt(
                prompt_template, doc_id, p.get("title", ""), p.get("text", ""),
                relations, retry_error=last_err if rec["attempts"] > 0 else None,
            ))
        print(f"[EXTRACTION] round {round_idx}: {len(pending)} passages, max_tokens={max_new_tokens}")
        outputs = generate_in_batches(llm, prompts, max_new_tokens, batch_size)

        next_pending = []
        for doc_id, raw in zip(pending, outputs):
            rec = logs[doc_id]
            rec["attempts"] += 1
            attempt_log = {
                "attempt": rec["attempts"],
                "raw_output": raw,
                "parse_ok": False,
                "valid_count": 0,
                "invalid_items": [],
            }
            try:
                payload = parse_json_payload(raw)
                valid, invalid = validate_triples_payload(payload, relations)
            except Exception as e:  # invalid JSON / schema / relation payload
                msg = f"{type(e).__name__}: {e}"
                rec["parse_errors"].append(msg)
                attempt_log["error"] = msg
                rec["attempt_logs"].append(attempt_log)
                if rec["attempts"] <= max_retries:
                    rec["retried"] = True
                    next_pending.append(doc_id)
                else:
                    rec["final_status"] = "parse_failed"
                    rec["final_valid"] = []
                    rec["final_invalid_items"] = []
                continue

            attempt_log["parse_ok"] = True
            attempt_log["valid_count"] = len(valid)
            attempt_log["invalid_items"] = invalid
            rec["attempt_logs"].append(attempt_log)

            if len(valid) == 0 and len(invalid) > 0 and rec["attempts"] <= max_retries:
                rec["last_attempt_error"] = f"{len(invalid)} triple(s) failed schema/relation validation"
                rec["retried"] = True
                next_pending.append(doc_id)
                continue

            rec["final_status"] = "ok" if valid else ("empty" if not invalid else "invalid_items_only")
            rec["final_valid"] = valid
            rec["final_invalid_items"] = invalid
        pending = next_pending

    for doc_id in subset_ids:
        rec = logs[doc_id]
        if rec["final_status"] is None:
            rec["final_status"] = "parse_failed"
            rec["final_valid"] = []
            rec["final_invalid_items"] = []

    # Groundedness filter + statistics
    triples_out = []
    status_counts = Counter()
    relation_counts = Counter()
    removed_rel_counts = Counter()
    parse_error_examples, invalid_item_examples, removed_examples = [], [], []
    parse_error_attempts = 0
    total_attempts = 0
    passages_retried = 0
    invalid_items_total = 0
    triples_before = 0
    triples_removed = 0
    passages_with_triples = 0

    log_path = f"{a.out}/extraction_log.jsonl"
    with open(log_path, "w", encoding="utf-8") as flog:
        for doc_id in subset_ids:
            rec = logs[doc_id]
            total_attempts += rec["attempts"]
            if rec["retried"]:
                passages_retried += 1
            status_counts[rec["final_status"]] += 1
            n_parse_err = len(rec["parse_errors"])
            parse_error_attempts += n_parse_err
            for err in rec["parse_errors"]:
                if len(parse_error_examples) < 5:
                    parse_error_examples.append({"doc_id": doc_id, "error": err})
            for inv in rec["final_invalid_items"]:
                invalid_items_total += 1
                if len(invalid_item_examples) < 5:
                    invalid_item_examples.append({
                        "doc_id": doc_id, "item": inv.get("item"), "reason": inv.get("reason")
                    })

            p = corpus[doc_id]
            kept, removed = apply_groundedness_filter(rec["final_valid"], p.get("text", ""))
            triples_before += len(rec["final_valid"])
            triples_removed += len(removed)
            if kept:
                passages_with_triples += 1
            for t in kept:
                out_row = {
                    "subject": t["subject"],
                    "relation": t["relation"],
                    "object": t["object"],
                    "source_doc_id": doc_id,
                }
                triples_out.append(out_row)
                relation_counts[t["relation"]] += 1
            for r in removed:
                removed_rel_counts[r["relation"]] += 1
                if len(removed_examples) < 10:
                    removed_examples.append({"doc_id": doc_id, **r})

            flog.write(json.dumps({
                "doc_id": doc_id,
                "attempts": rec["attempts"],
                "retried": rec["retried"],
                "final_status": rec["final_status"],
                "kept_count": len(kept),
                "removed_count": len(removed),
                "parse_errors": rec["parse_errors"],
                "attempt_logs": rec["attempt_logs"],
            }, ensure_ascii=False) + "\n")

    triples_path = f"{a.out}/kg_triples.jsonl"
    with open(triples_path, "w", encoding="utf-8") as f:
        for row in triples_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "passages_requested": len(subset_ids),
        "passages_processed": len(subset_ids),
        "passages_with_triples_after_filter": passages_with_triples,
        "passages_without_triples_after_filter": len(subset_ids) - passages_with_triples,
        "triples_before_groundedness_filter": triples_before,
        "triples_removed_by_groundedness_filter": triples_removed,
        "triples_after_groundedness_filter": len(triples_out),
        "groundedness_retention_rate": (len(triples_out) / triples_before) if triples_before else 0.0,
        "total_llm_attempts": total_attempts,
        "parse_error_attempts": parse_error_attempts,
        "passages_retried": passages_retried,
        "invalid_triples_in_final_responses": invalid_items_total,
        "final_status_counts": dict(status_counts),
        "relation_counts": dict(relation_counts.most_common()),
        "removed_relation_counts": dict(removed_rel_counts.most_common()),
        "parse_error_examples": parse_error_examples,
        "invalid_item_examples": invalid_item_examples,
        "removed_examples": removed_examples,
        "allowed_relations": list(relations),
        "model": cfg["llm"]["name"],
        "max_new_tokens": max_new_tokens,
        "max_retries": max_retries,
        "prompt_file": ext_cfg.get("prompt_file", "prompts/triple_extraction.txt"),
    }
    stats_path = f"{a.out}/extraction_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    rc = {
        "system_name": "phase3_triple_extraction",
        "phase": 3,
        "description": "LLM triple extraction from the 200 kg_subset passages with JSON validation, retries and groundedness filter",
        "models": {
            "llm": {"name": cfg["llm"]["name"], "where": cfg["where"], "temperature": 0},
        },
        "settings": {
            "prompt_file": ext_cfg.get("prompt_file", "prompts/triple_extraction.txt"),
            "max_new_tokens": max_new_tokens,
            "max_retries": max_retries,
            "batch_size": batch_size,
            "allowed_relations": list(relations),
            "groundedness": "normalized object substring in source passage text (word-boundary match)",
            "thinking": False,
        },
        "command": " ".join(["python"] + sys.argv),
        "date": datetime.date.today().isoformat(),
    }
    with open(f"{a.out}/run_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(rc, f, sort_keys=False, allow_unicode=True)

    print(f"[EXTRACTION] wrote {len(triples_out)} triples -> {triples_path}")
    print(f"[EXTRACTION] stats -> {stats_path}")
    print(f"  before filter: {triples_before}, removed: {triples_removed}, after: {len(triples_out)}")
    print(f"  parse-error attempts: {parse_error_attempts}/{total_attempts}, retried passages: {passages_retried}")


if __name__ == "__main__":
    main()
