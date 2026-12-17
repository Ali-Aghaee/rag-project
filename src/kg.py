"""Phase 3: Knowledge-graph indexing, entity linking, k-hop traversal with provenance,
verbalization, and shared-budget context packing for GraphRAG.

Only the Python standard library is used here so the module can be unit-tested on CPU.
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict


# Generic nodes that are usually extraction noise (bare relation words / common nouns).
# Single-token mentions of these nodes are ignored during entity linking.
GENERIC_NODE_STOPLIST = frozenset({
    "film", "films", "movie", "movies", "song", "songs", "album", "albums",
    "single", "singles", "director", "directors", "composer", "composers",
    "performer", "performers", "producer", "producers", "writer", "writers",
    "actor", "actors", "actress", "actresses", "author", "authors", "artist",
    "artists", "band", "bands", "series", "show", "character", "characters",
    "company", "companies", "country", "city", "state", "university", "college",
    "father", "mother", "son", "daughter", "child", "children", "spouse",
    "wife", "husband", "brother", "sister", "sibling", "grandfather",
    "grandmother", "english", "american", "british", "french", "german",
    "italian", "canadian", "indian", "australian", "spanish", "swedish",
    "japanese", "chinese", "russian", "irish",
})

# Relations that are useful for multi-hop QA are visited first when a node has many edges.
RELATION_PRIORITY = [
    "director", "performer", "composer", "producer", "writer", "screenwriter",
    "author", "creator", "date of birth", "date of death", "publication date",
    "date of publication", "inception", "country of citizenship",
    "country of origin", "country", "place of birth", "place of death",
    "place of burial", "father", "mother", "child", "spouse", "sibling",
    "grandfather", "grandmother", "occupation", "employer", "educated at",
    "founded by", "award received", "has part", "based on", "publisher",
    "position held", "cause of death", "genre", "language",
]
RELATION_RANK = {r: i for i, r in enumerate(RELATION_PRIORITY)}

# Only entity-valued relations are followed to the next BFS hop. Literal-valued
# relations (dates, nationalities, places, occupations, ...) are still collected as
# hop triples but their object nodes are not expanded further; this prevents hub
# nodes such as "American" or "15 July 1497" from flooding the traversal.
EXPANDABLE_RELATIONS = frozenset({
    "director", "performer", "composer", "producer", "writer", "screenwriter",
    "author", "creator", "father", "mother", "child", "spouse", "sibling",
    "grandfather", "grandmother", "parent", "son", "daughter", "brother",
    "sister", "husband", "wife", "partner", "uncle", "aunt", "cousin",
    "nephew", "niece", "maternal grandfather", "paternal grandfather",
    "maternal grandmother", "paternal grandmother", "half brother",
    "based on", "remake of", "inspired by", "pupil", "teacher",
})

_CHAR_MAP = str.maketrans({
    "ø": "o", "Ø": "o", "ł": "l", "Ł": "l", "ß": "ss", "æ": "ae",
    "Æ": "ae", "œ": "oe", "Œ": "oe", "đ": "d", "Đ": "d", "þ": "th",
    "Þ": "th",
})


def normalize_entity(text):
    """Normalize an entity name / question for matching.

    Steps: remove parentheticals, transliterate to ASCII where possible,
    lowercase, replace punctuation with spaces and collapse whitespace.
    """
    if text is None:
        return ""
    s = str(text)
    # Remove parenthetical expressions before tokenization
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = s.translate(_CHAR_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def normalize_plain(text):
    """Simple text normalization (keeps Unicode letters) used for grounding checks."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


class KnowledgeGraph:
    """In-memory knowledge graph loaded from the silver KG JSONL."""

    def __init__(self, rows):
        self.edges = []
        self.adj = defaultdict(list)  # normalized node -> list of edge indices
        self.node_display = {}        # normalized node -> most frequent raw surface form
        self.node_counts = Counter()
        self.node_degree = Counter()
        self.max_name_tokens = 1

        self.input_rows = 0
        self.empty_rows = 0
        self.self_loops = 0
        self.duplicate_rows = 0

        display_counts = defaultdict(Counter)
        seen = set()

        for row in rows:
            self.input_rows += 1
            if not isinstance(row, dict):
                self.empty_rows += 1
                continue
            s_raw = str(row.get("subject", "") or "").strip()
            r_raw = " ".join(str(row.get("relation", "") or "").lower().split())
            o_raw = str(row.get("object", "") or "").strip()
            doc = str(row.get("source_doc_id", "") or "").strip()
            if not s_raw or not r_raw or not o_raw or not doc:
                self.empty_rows += 1
                continue
            ns = normalize_entity(s_raw)
            no = normalize_entity(o_raw)
            if not ns or not no:
                self.empty_rows += 1
                continue
            if ns == no:
                self.self_loops += 1
                continue
            key = (ns, r_raw, no, doc)
            if key in seen:
                self.duplicate_rows += 1
                continue
            seen.add(key)

            display_counts[ns][s_raw] += 1
            display_counts[no][o_raw] += 1
            self.node_counts[ns] += 1
            self.node_counts[no] += 1
            self.node_degree[ns] += 1
            self.node_degree[no] += 1
            self.max_name_tokens = max(self.max_name_tokens, len(ns.split()), len(no.split()))

            idx = len(self.edges)
            self.edges.append({
                "index": idx,
                "subject": s_raw,
                "relation": r_raw,
                "object": o_raw,
                "source_doc_id": doc,
                "ns": ns,
                "no": no,
            })
            self.adj[ns].append(idx)
            self.adj[no].append(idx)

        for node, counts in display_counts.items():
            self.node_display[node] = counts.most_common(1)[0][0]
        self.node_names = set(self.node_display)
        # cap n-gram matching length for speed
        self.max_name_tokens = min(self.max_name_tokens, 30)

    @classmethod
    def from_jsonl(cls, path):
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return cls(rows)

    def stats(self):
        return {
            "input_triples": self.input_rows,
            "loaded_triples": len(self.edges),
            "unique_nodes": len(self.node_names),
            "empty_rows": self.empty_rows,
            "self_loops_skipped": self.self_loops,
            "exact_duplicates_skipped": self.duplicate_rows,
        }

    # ------------------------------------------------------------------ entity linking
    def link_entities(self, question):
        """Find graph nodes mentioned in the question.

        Uses greedy longest n-gram matching on normalized tokens, then filters
        single-word generic hub nodes. Returns normalized node names in order.
        """
        tokens = normalize_entity(question).split()
        if not tokens:
            return []
        linked = []
        seen = set()
        n_tokens = len(tokens)
        i = 0
        while i < n_tokens:
            max_j = min(n_tokens, i + self.max_name_tokens)
            match = None
            for j in range(max_j, i, -1):
                cand = " ".join(tokens[i:j])
                if cand in self.node_names:
                    match = (cand, j)
                    break
            if match is not None:
                cand, j = match
                is_generic_single = (" " not in cand) and (cand in GENERIC_NODE_STOPLIST)
                if not is_generic_single and cand not in seen:
                    seen.add(cand)
                    linked.append(cand)
                i = j
            else:
                i += 1
        return linked

    # ------------------------------------------------------------------ traversal
    def _rank_incident(self, node):
        edges = self.adj.get(node, [])
        if not edges:
            return []
        return sorted(
            edges,
            key=lambda ei: (
                RELATION_RANK.get(self.edges[ei]["relation"], 999),
                ei,
            ),
        )

    def traverse(self, start_nodes, k_hops=2, max_neighbors_per_node=40, max_triples=200):
        """Bidirectional BFS from start nodes up to k_hops, returning triples with hop/provenance.

        Every result triple keeps the original (subject, relation, object) direction and
        source_doc_id. Traversal follows edges in both directions so reverse relations
        (e.g. person -> film) are reachable too.
        """
        starts = []
        seen_start = set()
        for s in start_nodes:
            if s in self.adj and s not in seen_start:
                seen_start.add(s)
                starts.append(s)
        if not starts:
            return []

        visited = set(starts)
        frontier = list(starts)
        selected = []
        seen_triples = set()

        for hop in range(1, int(k_hops) + 1):
            next_frontier = []
            for u in frontier:
                incident = self._rank_incident(u)
                if max_neighbors_per_node and max_neighbors_per_node > 0:
                    incident = incident[:int(max_neighbors_per_node)]
                for ei in incident:
                    e = self.edges[ei]
                    tkey = (e["ns"], e["relation"], e["no"], e["source_doc_id"])
                    other = e["no"] if e["ns"] == u else e["ns"]
                    if tkey not in seen_triples:
                        seen_triples.add(tkey)
                        selected.append({
                            "subject": e["subject"],
                            "relation": e["relation"],
                            "object": e["object"],
                            "source_doc_id": e["source_doc_id"],
                            "ns": e["ns"],
                            "no": e["no"],
                            "hop": hop,
                        })
                        if max_triples and len(selected) >= int(max_triples):
                            return selected
                    if other not in visited and e["relation"] in EXPANDABLE_RELATIONS:
                        visited.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break
        return selected

    # ------------------------------------------------------------------ ranking / verbalization
    @staticmethod
    def verbalize(triple):
        return (f"{triple['subject']} — {triple['relation']} — "
                f"{triple['object']} [{triple['source_doc_id']}]")

    @staticmethod
    def rank_docs(triples, max_docs=50):
        """Rank provenance documents of traversal triples.

        Documents supported by closer (lower-hop) and higher-priority relations rank first.
        Ties are broken by first appearance for determinism.
        """
        scores = defaultdict(float)
        order = {}
        for t in triples:
            doc = t.get("source_doc_id")
            if not doc:
                continue
            if doc not in order:
                order[doc] = len(order)
            w = 1.0 / max(1, int(t.get("hop", 1)))
            if t.get("relation") in RELATION_RANK:
                w *= 1.25
            scores[doc] += w
        ranked = sorted(scores, key=lambda d: (-scores[d], order[d], d))
        if max_docs and max_docs > 0:
            ranked = ranked[:int(max_docs)]
        return ranked


def pack_graph_context(statements, passages, count_tokens_fn, max_tokens=1800,
                       max_statements=40, max_fact_tokens=600):
    """Pack verbalized facts and passages into one shared token budget.

    statements: list of (statement_text, source_doc_id) tuples in priority order.
    passages: list of corpus passage dicts in priority order.
    Returns dict with:
      facts_text, passages_text, included_statement_docs, included_statement_count,
      included_passage_ids, used_tokens
    """
    facts_lines = []
    stmt_docs = []
    seen_stmt_docs = set()
    fact_tokens = 0

    for stmt_text, doc_id in statements:
        if max_statements and len(facts_lines) >= int(max_statements):
            break
        line = f"- {stmt_text}"
        line_tokens = count_tokens_fn(line)
        extra = line_tokens + (count_tokens_fn("\n") if facts_lines else 0)
        if max_fact_tokens and fact_tokens + extra > int(max_fact_tokens):
            break
        if fact_tokens + extra > int(max_tokens):
            break
        facts_lines.append(line)
        fact_tokens += extra
        if doc_id and doc_id not in seen_stmt_docs:
            seen_stmt_docs.add(doc_id)
            stmt_docs.append(doc_id)

    facts_text = "\n".join(facts_lines)
    # Reserve room for the separator between facts and passages when both exist
    sep_tokens = count_tokens_fn("\n\n") if facts_lines else 0
    remaining = int(max_tokens) - fact_tokens - sep_tokens
    included_passages = []
    passages_text = ""

    if remaining > 20:
        # Local import avoids circular dependencies and keeps module import light.
        try:
            from packing import pack_context
        except ImportError:  # pragma: no cover - package-style import fallback
            from .packing import pack_context
        passages_text, included_passages = pack_context(
            passages, count_tokens_fn, max_tokens=remaining, policy="drop"
        )

    if facts_text and passages_text:
        combined = facts_text + "\n\n" + passages_text
    elif facts_text:
        combined = facts_text
    else:
        combined = passages_text
    used_tokens = count_tokens_fn(combined) if combined else 0

    return {
        "facts_text": facts_text,
        "passages_text": passages_text,
        "included_statement_docs": stmt_docs,
        "included_statement_count": len(facts_lines),
        "included_passage_ids": included_passages,
        "used_tokens": used_tokens,
    }
