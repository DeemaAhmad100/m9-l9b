"""Challenge Tier 2 — Embedding-based candidate ranker.

Replaces the rule-based three-signal cascade in disambiguate() with a
learned ranker using sentence-transformer embeddings.

Algorithm
---------
Candidate representation
    For each candidate node, we build a natural-language description:
        "Name: {name}. Type: {domain_label}. Related to: {neighbor names}."
    Neighbor names are fetched from Neo4j (1-hop, up to 5 neighbors).

Query representation
    The context window (±50 chars around the span) is embedded together
    with the surface form:
        "Surface: {surface}. Context: {window}."

Ranking
    Cosine similarity between query embedding and each candidate embedding.
    The highest-scoring candidate wins if its margin over the runner-up
    exceeds MARGIN_THRESHOLD; otherwise abstain ("nil-ambiguous").

The model (all-MiniLM-L6-v2) is loaded once at module import and cached
on the module object to avoid re-loading on every call.
"""
from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Small, fast, high-quality model — 22 MB download on first use.
_MODEL_NAME = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None

# Minimum cosine-similarity margin between rank-1 and rank-2 candidates
# required to commit to a prediction; below this we abstain.
MARGIN_THRESHOLD = 0.02


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def _neighbor_names(driver, cand_id: str, limit: int = 5) -> list[str]:
    """Return up to `limit` neighbor node names for a candidate."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (c:Entity {id: $cand_id})-[]-(n:Entity)
            WHERE n.name IS NOT NULL
            RETURN n.name AS name
            LIMIT $limit
            """,
            cand_id=cand_id,
            limit=limit,
        )
        return [r["name"] for r in result]


def _candidate_text(driver, cand: dict) -> str:
    """Build a natural-language description of a candidate node."""
    label = cand["labels"][0] if cand["labels"] else "Entity"
    neighbors = _neighbor_names(driver, cand["id"])
    related = ", ".join(neighbors) if neighbors else "none"
    return f"Name: {cand['name']}. Type: {label}. Related to: {related}."


def _context_window(text: str, start: int, end: int, window: int = 50) -> str:
    """Extract a ±window character context around the span."""
    left = max(0, start - window)
    right = min(len(text), end + window)
    return text[left:right]


def disambiguate_embedding(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
    surface: str = "",
    text: str = "",
    start: int = 0,
    end: int = 0,
) -> tuple[dict | None, str]:
    """Embedding-based candidate disambiguator.

    Drop-in replacement for linker.disambiguate.disambiguate(); same
    return contract: (chosen_dict_or_None, reason_token).

    Reason tokens returned:
      "nil-no-candidates"    — empty candidate list
      "resolved-unique"      — only one candidate
      "resolved-by-embed"    — embedding ranking was decisive (margin >= threshold)
      "nil-ambiguous"        — top-2 scores within MARGIN_THRESHOLD of each other
    """
    if not candidates_:
        return None, "nil-no-candidates"
    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"

    model = _get_model()

    # Build candidate embeddings.
    cand_texts = [_candidate_text(driver, c) for c in candidates_]
    cand_embeddings = model.encode(cand_texts, convert_to_tensor=True)

    # Build query embedding.
    window = _context_window(text, start, end) if text else surface
    query_text = f"Surface: {surface}. Context: {window}."
    query_embedding = model.encode(query_text, convert_to_tensor=True)

    # Cosine similarity scores.
    sims = cos_sim(query_embedding, cand_embeddings)[0].tolist()

    # Rank candidates by similarity descending.
    ranked = sorted(zip(sims, candidates_), key=lambda x: x[0], reverse=True)
    best_score, best_cand = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0

    margin = best_score - second_score
    if margin >= MARGIN_THRESHOLD:
        return best_cand, "resolved-by-embed"
    return None, "nil-ambiguous"


def link_embedding(
    driver,
    doc_id: str,
    text: str,
    ner_spans: list[tuple[int, int, str, str]],
) -> list:
    """Embedding-ranker variant of link().

    Uses disambiguate_embedding() instead of the rule-based cascade for
    spans with more than one candidate. Signature matches link() so the
    two can be compared directly.
    """
    from linker.candidates import candidates
    from linker.types import LinkResult

    results = []
    doc_resolved = []

    for start, end, surface, ner_label in ner_spans:
        cands = candidates(driver, surface)

        if not cands:
            chosen, reason = None, "nil-no-candidates"
        elif len(cands) == 1:
            chosen, reason = cands[0], "resolved-unique"
        else:
            chosen, reason = disambiguate_embedding(
                driver, cands, ner_label, doc_resolved,
                surface=surface, text=text, start=start, end=end,
            )

        result = LinkResult(
            doc_id=doc_id,
            start=start,
            end=end,
            surface=surface,
            predicted_node_id=chosen["id"] if chosen else None,
            predicted_type_label=chosen["labels"][0] if chosen else None,
            reason=reason,
        )
        results.append(result)
        doc_resolved.append(result)

    return results
