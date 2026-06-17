"""Linker orchestrator.

Wires candidates() -> disambiguate() into one pass over the NER spans of
a document, producing one LinkResult per span.

Challenge Tier 1 — Co-reference resolution layer
-------------------------------------------------
When use_coref=True (the default), the first unambiguous resolution of a
surface form within a document is cached and reused for subsequent
mentions of the same surface (case-insensitive). Co-reference does NOT
carry across documents (the cache is per link() call).

The reason token "resolved-by-coref" is used for recycled resolutions so
downstream analysis can distinguish them from fresh cascade runs.
"""
from linker.candidates import candidates
from linker.disambiguate import disambiguate
from linker.types import LinkResult

# Reason tokens that represent a confident resolution (eligible to seed the
# co-reference cache for Tier 1).
_CONFIDENT_REASONS = frozenset({
    "resolved-unique",
    "resolved-by-type",
    "resolved-by-hierarchy",
    "resolved-by-context",
})


def link(
    driver,
    doc_id: str,
    text: str,
    ner_spans: list[tuple[int, int, str, str]],
    use_coref: bool = True,
) -> list[LinkResult]:
    """Orchestrate the linker pipeline for one document.

    Args:
      driver: an open neo4j.GraphDatabase driver.
      doc_id: identifier of this document (propagated into every LinkResult).
      text: the document text (currently unused inside the function; reserved
        for future context features — keep the parameter in the signature
        because the Integration repo calls link() with it).
      ner_spans: a list of (start, end, surface, ner_label) tuples in
        document order.
      use_coref: when True (default), cache the first confident resolution
        per surface form and reuse it for subsequent same-surface mentions
        within this document (Tier 1 extension).

    Returns: list[LinkResult], one per input span, in the same order.

    Iterate in document order so that doc_resolved grows monotonically and
    the co-occurrence signal builds up as the document is walked.
    """
    results = []
    doc_resolved = []
    # Tier 1: surface.lower() -> chosen_dict (None for NIL)
    coref_cache: dict[str, dict | None] = {}

    for start, end, surface, ner_label in ner_spans:
        surface_key = surface.lower()

        # --- Tier 1: reuse cached resolution if available ---
        if use_coref and surface_key in coref_cache:
            cached_chosen = coref_cache[surface_key]
            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=cached_chosen["id"] if cached_chosen else None,
                predicted_type_label=cached_chosen["labels"][0] if cached_chosen else None,
                reason="resolved-by-coref",
            )
            results.append(result)
            doc_resolved.append(result)
            continue

        # --- Normal cascade ---
        cands = candidates(driver, surface)

        if not cands:
            chosen, reason = None, "nil-no-candidates"
        elif len(cands) == 1:
            chosen, reason = cands[0], "resolved-unique"
        else:
            chosen, reason = disambiguate(driver, cands, ner_label, doc_resolved)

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

        # Seed the co-reference cache on confident resolutions only.
        if use_coref and reason in _CONFIDENT_REASONS:
            coref_cache[surface_key] = chosen

    return results
