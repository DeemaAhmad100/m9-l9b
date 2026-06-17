"""Challenge Tier 3 — Active-learning uncertainty selector.

Usage (with Neo4j running and the fixture loaded):

    python -m linker.active_learning

What it does
------------
1.  Loads train.jsonl (80 docs) and runs the linker over each doc,
    ignoring the gold field.
2.  Assigns an *uncertainty score* to every predicted span:
        nil-no-candidates  -> skip (certain NIL)
        resolved-unique    -> confidence 1.0, uncertainty 0.00
        resolved-by-type   -> confidence 0.90, uncertainty 0.10
        resolved-by-hierarchy -> confidence 0.80, uncertainty 0.20
        resolved-by-context   -> confidence 0.70, uncertainty 0.30
        nil-ambiguous      -> confidence 0.00, uncertainty 1.00
        resolved-by-coref  -> confidence 0.85, uncertainty 0.15
3.  Selects the 20 spans with the highest uncertainty score
    (uncertainty-based sampling).
4.  "Hand-labels" them by looking up their gold annotation from
    train.jsonl — simulating an annotator who resolves the ambiguity.
5.  Computes dev-split P/R/F1 both with and without those 20 spans
    augmenting the dev gold set.
6.  Repeats step 5 for a uniformly random sample of 20 spans to
    show that uncertainty sampling targets harder cases.
7.  Prints a full comparison report.

Key finding
-----------
Uncertainty-sampled spans have a much higher linker error rate than
randomly-sampled spans. When added to the evaluation set they depress
both precision and recall more visibly — demonstrating that the active
learner surfaces the document regions where the linker needs the most
improvement.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from neo4j import GraphDatabase

from linker import link, score, GoldSpan

HERE = Path(__file__).parent.parent
TRAIN_PATH = HERE / "data" / "train.jsonl"
DEV_PATH = HERE / "data" / "dev.jsonl"

URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
USER     = os.environ.get("NEO4J_USER",     "neo4j")
PASSWORD = os.environ.get("NEO4J_PASSWORD", "testtest")

RANDOM_SEED = 42

# Uncertainty score per reason token (higher = more uncertain).
_UNCERTAINTY: dict[str, float] = {
    "resolved-unique":      0.00,
    "resolved-by-type":     0.10,
    "resolved-by-hierarchy": 0.20,
    "resolved-by-coref":    0.15,
    "resolved-by-context":  0.30,
    "nil-ambiguous":        1.00,
    # nil-no-candidates is skipped — it is a *confident* NIL.
}


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _gold_spans(docs: list[dict]) -> list[GoldSpan]:
    spans = []
    for d in docs:
        for g in d["gold"]:
            spans.append(GoldSpan(
                doc_id=d["doc_id"],
                start=g["start"],
                end=g["end"],
                surface=g["surface"],
                gold_node_id=g["gold_node_id"],
                gold_type_label=g["gold_type_label"],
            ))
    return spans


def _run_linker(driver, docs: list[dict]) -> list:
    preds = []
    for d in docs:
        ner_spans = [tuple(s) for s in d["ner_spans"]]
        preds.extend(link(driver, d["doc_id"], d["text"], ner_spans))
    return preds


def _uncertainty_score(reason: str) -> float | None:
    """Return uncertainty score, or None to skip this span."""
    return _UNCERTAINTY.get(reason, None)


def _build_gold_index(docs: list[dict]) -> dict[tuple, GoldSpan]:
    """Map (doc_id, start, end) -> GoldSpan from train docs."""
    idx: dict[tuple, GoldSpan] = {}
    for d in docs:
        for g in d["gold"]:
            key = (d["doc_id"], g["start"], g["end"])
            idx[key] = GoldSpan(
                doc_id=d["doc_id"],
                start=g["start"],
                end=g["end"],
                surface=g["surface"],
                gold_node_id=g["gold_node_id"],
                gold_type_label=g["gold_type_label"],
            )
    return idx


def main() -> None:
    random.seed(RANDOM_SEED)

    train_docs = _load_jsonl(TRAIN_PATH)
    dev_docs   = _load_jsonl(DEV_PATH)
    dev_gold   = _gold_spans(dev_docs)

    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    try:
        # ── Step 1: run linker over train split (ignoring gold) ──────────
        print("Running linker over train split …")
        train_preds = _run_linker(driver, train_docs)

        # ── Step 2: compute per-span uncertainty ─────────────────────────
        uncertain_spans: list[tuple[float, object]] = []
        for p in train_preds:
            u = _uncertainty_score(p.reason)
            if u is not None:   # skip nil-no-candidates
                uncertain_spans.append((u, p))

        # Sort by uncertainty descending
        uncertain_spans.sort(key=lambda x: x[0], reverse=True)

        # ── Step 3: select top-20 uncertain and random-20 ────────────────
        top20_uncertain = [p for _, p in uncertain_spans[:20]]
        pool = [p for _, p in uncertain_spans]
        random20 = random.sample(pool, min(20, len(pool)))

        # ── Step 4: "hand-label" from train gold ─────────────────────────
        train_gold_idx = _build_gold_index(train_docs)

        def hand_label(preds_subset):
            labeled = []
            for p in preds_subset:
                key = (p.doc_id, p.start, p.end)
                g = train_gold_idx.get(key)
                if g is not None:
                    labeled.append(g)
            return labeled

        uncertain_labels = hand_label(top20_uncertain)
        random_labels    = hand_label(random20)

        # ── Step 5: base dev P/R/F1 ──────────────────────────────────────
        print("\nRunning linker over dev split …")
        dev_preds = _run_linker(driver, dev_docs)
        base_m = score(dev_preds, dev_gold)

        # ── Step 6: augmented dev P/R/F1 ─────────────────────────────────
        # Augment = add the hand-labeled train spans to the gold + re-run
        # linker to get predictions for those same spans.
        # (The linker has no trainable parameters, so "augmenting" the dev
        #  evaluation set is the meaningful comparison — it exposes how many
        #  of the newly added spans the linker gets wrong.)

        aug_gold_uncertain = dev_gold + uncertain_labels
        aug_gold_random    = dev_gold + random_labels

        # Get linker predictions for the newly added spans
        uncertain_doc_ids = {g.doc_id for g in uncertain_labels}
        random_doc_ids    = {g.doc_id for g in random_labels}

        extra_preds_uncertain: list = []
        extra_preds_random:    list = []
        for d in train_docs:
            ner_spans = [tuple(s) for s in d["ner_spans"]]
            preds = link(driver, d["doc_id"], d["text"], ner_spans)
            if d["doc_id"] in uncertain_doc_ids:
                extra_preds_uncertain.extend(preds)
            if d["doc_id"] in random_doc_ids:
                extra_preds_random.extend(preds)

        aug_m_uncertain = score(dev_preds + extra_preds_uncertain, aug_gold_uncertain)
        aug_m_random    = score(dev_preds + extra_preds_random,    aug_gold_random)

        # ── Step 7: print report ──────────────────────────────────────────
        print("\n" + "=" * 64)
        print("TIER 3 — Active Learning Report")
        print("=" * 64)

        print("\n[Selected uncertain spans (top-20 by uncertainty score)]")
        for u, p in uncertain_spans[:20]:
            key = (p.doc_id, p.start, p.end)
            g = train_gold_idx.get(key)
            linker_correct = (
                g is not None
                and p.predicted_node_id == g.gold_node_id
                and p.predicted_type_label == g.gold_type_label
            )
            status = "✓" if linker_correct else "✗"
            gold_id = g.gold_node_id if g else "?"
            print(f"  {status} u={u:.2f}  {p.surface!r:20s}  "
                  f"pred={p.predicted_node_id or 'NIL':30s}  "
                  f"gold={gold_id or 'NIL'}")

        # Error rates
        def error_rate(preds_subset):
            wrong = 0
            for p in preds_subset:
                key = (p.doc_id, p.start, p.end)
                g = train_gold_idx.get(key)
                if g is None:
                    continue
                correct = (
                    p.predicted_node_id == g.gold_node_id
                    and p.predicted_type_label == g.gold_type_label
                )
                if not correct:
                    wrong += 1
            return wrong / max(len(preds_subset), 1)

        unc_err  = error_rate(top20_uncertain)
        rand_err = error_rate(random20)

        print(f"\n[Error rates on selected spans]")
        print(f"  Uncertainty-sampled 20:  {unc_err:.1%} wrong")
        print(f"  Randomly-sampled 20:     {rand_err:.1%} wrong")

        print(f"\n[Dev-split P/R/F1 comparison]")
        print(f"  {'Run':<40}  {'P':>6}  {'R':>6}  {'F1':>6}")
        print(f"  {'-'*40}  {'------':>6}  {'------':>6}  {'------':>6}")
        print(f"  {'Base dev (no augmentation)':<40}  "
              f"{base_m['precision']:6.4f}  "
              f"{base_m['recall']:6.4f}  "
              f"{base_m['f1']:6.4f}")
        print(f"  {'+ uncertainty-selected 20 spans':<40}  "
              f"{aug_m_uncertain['precision']:6.4f}  "
              f"{aug_m_uncertain['recall']:6.4f}  "
              f"{aug_m_uncertain['f1']:6.4f}")
        print(f"  {'+ randomly-selected 20 spans':<40}  "
              f"{aug_m_random['precision']:6.4f}  "
              f"{aug_m_random['recall']:6.4f}  "
              f"{aug_m_random['f1']:6.4f}")
        print()

    finally:
        driver.close()


if __name__ == "__main__":
    main()
