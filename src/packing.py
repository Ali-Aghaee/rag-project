"""Mechanism Core B (Part 1): context packing with token budget and LLM tokenizer."""


def format_passage(p):
    """Formats a single passage with its doc_id and title."""
    title = p.get("title", "").strip()
    text = p.get("text", "").strip()
    return f'[{p["doc_id"]}] {title}: {text}'


def pack_context(passages, count_tokens_fn, max_tokens=1800, policy="truncate"):
    """
    Packs passages in ranked priority order up to max_tokens budget.

    count_tokens_fn: function (text -> int) using LLM's tokenizer.
    policy: 'truncate' (trims last passage to fit) or 'drop' (omits if doesn't fit).
    Returns (packed_context_str, list_of_included_doc_ids).
    """
    parts = []
    included_ids = []
    current_tokens = 0

    for p in passages:
        formatted = format_passage(p)
        tokens_p = count_tokens_fn(formatted)

        # Separator cost between passages (e.g. "\n\n")
        sep_tokens = count_tokens_fn("\n\n") if parts else 0

        if current_tokens + sep_tokens + tokens_p <= max_tokens:
            parts.append(formatted)
            included_ids.append(p["doc_id"])
            current_tokens += sep_tokens + tokens_p
        else:
            remaining = max_tokens - current_tokens - sep_tokens
            if policy == "truncate" and remaining > 20:  # only truncate if meaningful tokens remain
                # Truncate text portion of passage to fit
                # We can approximate with words or binary search
                words = formatted.split()
                lo, hi = 0, len(words)
                best_sub = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    sub = " ".join(words[:mid])
                    if count_tokens_fn(sub) <= remaining:
                        best_sub = sub
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best_sub:
                    parts.append(best_sub)
                    included_ids.append(p["doc_id"])
            # If policy == "drop" or remaining <= 20, we simply break
            break

    return "\n\n".join(parts), included_ids
