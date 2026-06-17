"""Disambiguation: pick a single candidate, or abstain (NIL).

Inputs to disambiguate():
  - candidates_ : the list returned by linker.candidates.candidates()
  - ner_label   : the spaCy NER label of the span (e.g., "ORG", "GPE", "FOOD")
  - doc_resolved: the list of LinkResult records already resolved in this
                  document (in document order). Used for co-occurrence
                  signal — a candidate that connects (1 hop in Cypher) to
                  an already-resolved entity is more likely correct.

Required signals (any subset whose combination cleanly resolves the
candidate set, in priority order):
  (a) Length-1 candidate list -> resolved-unique.
  (b) Type compatibility via NER_LABEL_TO_KG_TYPE -> resolved-by-type
      when exactly one candidate matches the allowed labels.
  (c) Hierarchical type compatibility via [:SUBCLASS_OF*0..] -> e.g.,
      a candidate of label :Cuisine resolves when ner_label is "FOOD"
      because :Cuisine is reachable under the type-compatible umbrella.
      reason token = "resolved-by-hierarchy".
  (d) Co-occurrence with doc_resolved entities via 1-hop Cypher MATCH:
      among the surviving candidates, prefer the one with the highest
      neighbour overlap. reason token = "resolved-by-context".
  (e) None of the above resolve -> (None, "nil-no-candidates") when
      candidates_ is empty, else (None, "nil-ambiguous").

Returns: (chosen_candidate_dict_or_None, reason_token).
"""


# NER label -> set of KG labels that are directly type-compatible.
NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON": {"Author"},
    "ORG": {"Author"},
    "GPE": {"Cuisine"},
    "FOOD": {"Cuisine", "Ingredient"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE": {"Technique"},
}


def _filter_by_type(pool, allowed_types):
    if not allowed_types:
        return pool
    return [c for c in pool if set(c["labels"]) & allowed_types]


def _ancestor_labels(driver, cand_id):
    with driver.session() as session:
        result = session.run(
            """
            MATCH (c:Entity {id: $cand_id})
            MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
            RETURN collect(labels(ancestor)) AS ancestor_labels
            """,
            cand_id=cand_id,
        )
        record = result.single()
        flat = set()
        if record:
            for labels_list in record["ancestor_labels"]:
                flat.update(labels_list)
        return flat


def _filter_by_hierarchy(driver, pool, allowed_types):
    if not allowed_types:
        return pool
    survivors = []
    for c in pool:
        if _ancestor_labels(driver, c["id"]) & allowed_types:
            survivors.append(c)
    return survivors


def _co_occurrence_overlap(driver, cand_id, resolved_ids):
    if not resolved_ids:
        return 0
    with driver.session() as session:
        result = session.run(
            """
            MATCH (c:Entity {id: $cand_id})-[]-(neighbor:Entity)
            WHERE neighbor.id IN $resolved_ids
            RETURN count(neighbor) AS overlap
            """,
            cand_id=cand_id,
            resolved_ids=resolved_ids,
        )
        record = result.single()
        return record["overlap"] if record else 0


def disambiguate(driver, candidates_, ner_label, doc_resolved):
    if not candidates_:
        return None, "nil-no-candidates"

    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"

    allowed_types = NER_LABEL_TO_KG_TYPE.get(ner_label, set())

    pool = candidates_
    type_survivors = _filter_by_type(pool, allowed_types)
    if len(type_survivors) == 1:
        return type_survivors[0], "resolved-by-type"
    if type_survivors:
        pool = type_survivors

    hierarchy_survivors = _filter_by_hierarchy(driver, pool, allowed_types)
    if len(hierarchy_survivors) == 1:
        return hierarchy_survivors[0], "resolved-by-hierarchy"
    if hierarchy_survivors:
        pool = hierarchy_survivors

    resolved_ids = [
        r.predicted_node_id for r in doc_resolved if r.predicted_node_id is not None
    ]
    if resolved_ids and len(pool) >= 2:
        overlaps = {
            c["id"]: _co_occurrence_overlap(driver, c["id"], resolved_ids)
            for c in pool
        }
        max_overlap = max(overlaps.values())
        if max_overlap > 0:
            winners = [c for c in pool if overlaps[c["id"]] == max_overlap]
            if len(winners) == 1:
                return winners[0], "resolved-by-context"

    return None, "nil-ambiguous"