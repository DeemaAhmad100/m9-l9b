"""Linker P/R/F1 scoring."""
from collections import defaultdict
from linker.types import LinkResult, GoldSpan


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples.

    Triple-stated methodology (verbatim in lab-spec.md, lab guide page, and
    this docstring):

    - Predictions are filtered to the gold span set (same doc_id, start, end)
      before scoring; predictions on spans absent from gold are dropped.
    - A span is a true positive iff the predicted (node_id, type_label)
      EXACTLY matches gold AND gold is non-NIL.
    - A prediction of a wrong (node_id, type_label) on a non-NIL gold is a
      false positive AND a false negative on that span.
    - A NIL prediction on a non-NIL gold is a false negative only.
    - A non-NIL prediction on a NIL gold is a false positive only.
    - A NIL prediction on a NIL gold is a true negative (not counted in
      precision or recall).
    - Aggregation is macro-average across documents (per-doc P/R/F1 averaged
      with equal weight per doc; docs with no gold spans are skipped).

    Returns {'precision': float, 'recall': float, 'f1': float}.
    """
    gold_index = {}
    gold_by_doc = defaultdict(list)
    for g in gold:
        key = (g.doc_id, g.start, g.end)
        gold_index[key] = g
        gold_by_doc[g.doc_id].append(g)

    pred_index = {}
    for p in predictions:
        key = (p.doc_id, p.start, p.end)
        if key in gold_index:
            pred_index[key] = p

    per_doc_metrics = []

    for doc_id, gold_spans in gold_by_doc.items():
        if not gold_spans:
            continue

        tp = fp = fn = 0

        for g in gold_spans:
            key = (g.doc_id, g.start, g.end)
            p = pred_index.get(key)

            gold_is_nil = g.gold_node_id is None
            pred_is_nil = (p is None) or (p.predicted_node_id is None)
            pred_tuple = (p.predicted_node_id, p.predicted_type_label) if p else None
            gold_tuple = (g.gold_node_id, g.gold_type_label)

            if gold_is_nil:
                if not pred_is_nil:
                    fp += 1
                # NIL prediction on NIL gold = true negative, not counted
            else:
                if pred_is_nil:
                    fn += 1
                elif pred_tuple == gold_tuple:
                    tp += 1
                else:
                    fp += 1
                    fn += 1

        precision_denom = tp + fp
        recall_denom = tp + fn

        precision = tp / precision_denom if precision_denom > 0 else 0.0
        recall = tp / recall_denom if recall_denom > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_doc_metrics.append((precision, recall, f1))

    if not per_doc_metrics:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    n = len(per_doc_metrics)
    return {
        "precision": sum(m[0] for m in per_doc_metrics) / n,
        "recall": sum(m[1] for m in per_doc_metrics) / n,
        "f1": sum(m[2] for m in per_doc_metrics) / n,
    }
