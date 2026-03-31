"""
MWE-level evaluation metrics following the official PARSEME shared task
evaluation methodology (evaluate.py from PARSEME 1.2 shared task tools).

Key differences from a naive implementation:
1. UNLABELED matching: MWE predictions are matched by position sets only,
   ignoring MWE category/type. This matches the official PARSEME "Global"
   and "Unseen-in-train" evaluation sections.

2. Seen/unseen partitioning: BOTH gold AND predicted MWEs are filtered by
   whether their lemma multiset appears in training data. The FP for the
   unseen partition counts only predictions with unseen lemma multisets,
   NOT all wrong predictions (global FP).

3. Canonical form: Uses sorted multiset of LEMMA values (case-sensitive,
   no MWE type), matching PARSEME's FrozenCounter-based comparison.

Reference: data/raw/sharedtask-data/1.2/bin/evaluate.py
"""

from typing import List, Dict, Set, Tuple


def compute_mwe_metrics(
    predicted_mwes: List[List[Dict]],
    gold_mwes: List[List[Dict]],
    sentences: List[Dict],
    train_mwes: Set[tuple],
) -> Dict[str, float]:
    """
    Compute PARSEME-style MWE-level precision, recall, and F1.

    Follows the official PARSEME evaluation:
    - UNLABELED matching (position-only, ignoring MWE type)
    - Seen/unseen based on sorted lemma multiset (no type, case-sensitive)
    - Both gold and predictions filtered by seen/unseen for partition metrics

    Args:
        predicted_mwes: List of lists of predicted MWE spans per sentence.
            Each span: {'type': str, 'positions': tuple/list of int}
        gold_mwes: List of lists of gold MWE spans per sentence.
            Each span: {'type': str, 'positions': tuple/list, 'words': tuple, 'lemmas': tuple}
        sentences: List of parsed sentence dictionaries (must have 'lemmas' field).
        train_mwes: Set of canonical MWE tuples (sorted lemma multisets) from training.

    Returns:
        Dictionary with:
        - global_precision, global_recall, global_f1
        - unseen_precision, unseen_recall, unseen_f1
    """
    # Global metrics
    global_tp = 0
    global_fp = 0
    global_fn = 0

    # Unseen metrics (PARSEME partition)
    unseen_tp = 0
    unseen_fp = 0
    unseen_fn = 0

    for sent_idx in range(len(predicted_mwes)):
        pred_spans = predicted_mwes[sent_idx]
        gold_spans = gold_mwes[sent_idx]
        sent = sentences[sent_idx]

        # ---- UNLABELED: position-only sets (frozensets for matching) ----
        pred_positions = set()
        for span in pred_spans:
            pos = frozenset(span["positions"])
            pred_positions.add(pos)

        gold_positions = set()
        for span in gold_spans:
            pos = frozenset(span["positions"])
            gold_positions.add(pos)

        # Global metrics (unlabeled matching, same as PARSEME Global)
        matched = pred_positions & gold_positions
        global_tp += len(matched)
        global_fp += len(pred_positions - gold_positions)
        global_fn += len(gold_positions - pred_positions)

        # ---- Classify gold MWEs as seen/unseen ----
        gold_unseen_positions = set()
        for span in gold_spans:
            pos = frozenset(span["positions"])
            canonical = _get_canonical_lemmas(span, sent)
            if canonical not in train_mwes:
                gold_unseen_positions.add(pos)

        # ---- Classify predicted MWEs as seen/unseen ----
        # Following PARSEME: predictions are ALSO filtered by seen/unseen
        # The lemmas come from the original sentence at the predicted positions
        pred_unseen_positions = set()
        for span in pred_spans:
            pos = frozenset(span["positions"])
            # Look up lemmas from the sentence at predicted positions
            lemmas = _get_lemmas_at_positions(span["positions"], sent)
            canonical = tuple(sorted(lemmas))
            if canonical not in train_mwes:
                pred_unseen_positions.add(pos)

        # Unseen metrics: BOTH gold and pred filtered to unseen partition
        # (matches PARSEME "Unseen-in-train" evaluation)
        unseen_matched = pred_unseen_positions & gold_unseen_positions
        unseen_tp += len(unseen_matched)
        unseen_fp += len(pred_unseen_positions - gold_unseen_positions)
        unseen_fn += len(gold_unseen_positions - pred_unseen_positions)

    # Compute precision, recall, F1
    global_precision = _safe_divide(global_tp, global_tp + global_fp) * 100
    global_recall = _safe_divide(global_tp, global_tp + global_fn) * 100
    global_f1 = _safe_f1(global_precision, global_recall)

    unseen_precision = _safe_divide(unseen_tp, unseen_tp + unseen_fp) * 100
    unseen_recall = _safe_divide(unseen_tp, unseen_tp + unseen_fn) * 100
    unseen_f1 = _safe_f1(unseen_precision, unseen_recall)

    return {
        "global_precision": global_precision,
        "global_recall": global_recall,
        "global_f1": global_f1,
        "global_tp": global_tp,
        "global_fp": global_fp,
        "global_fn": global_fn,
        "unseen_precision": unseen_precision,
        "unseen_recall": unseen_recall,
        "unseen_f1": unseen_f1,
        "unseen_tp": unseen_tp,
        "unseen_fp": unseen_fp,
        "unseen_fn": unseen_fn,
    }


def _get_canonical_lemmas(span: Dict, sent: Dict) -> tuple:
    """
    Get the canonical lemma multiset for an MWE span.

    Uses sorted tuple of lemmas as a hashable multiset representation,
    matching PARSEME's FrozenCounter-based comparison.

    Args:
        span: MWE span dict (may have 'lemmas' key).
        sent: Sentence dict with 'lemmas' and 'words' lists.

    Returns:
        Sorted tuple of lemma strings (canonical form).
    """
    if "lemmas" in span:
        return tuple(sorted(span["lemmas"]))
    else:
        return tuple(sorted(
            _get_lemmas_at_positions(span["positions"], sent)
        ))


def _get_lemmas_at_positions(positions, sent: Dict) -> list:
    """
    Look up lemma values at specific positions in a sentence.

    Args:
        positions: Iterable of token position indices.
        sent: Sentence dict with 'lemmas' list.

    Returns:
        List of lemma strings at the given positions.
    """
    lemmas_list = sent.get("lemmas", sent.get("words", []))
    return [lemmas_list[p] for p in positions if p < len(lemmas_list)]


def _safe_divide(numerator: int, denominator: int) -> float:
    """Safe division, returns 0.0 if denominator is 0."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _safe_f1(precision: float, recall: float) -> float:
    """Compute F1 from precision and recall (already in percentage)."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
