"""
Evaluation for MWE detection using PARSEME-style MWE-level metrics.

The PARSEME shared task evaluation considers an MWE prediction correct ONLY
if ALL tokens of the MWE are correctly identified (exact span matching).

Two evaluation modes:
1. Global MWE: evaluates on all MWEs in the test set
2. Unseen MWE: evaluates only on MWEs whose lemma combination was NOT seen
   in the training set (the main metric of PARSEME 1.2)

Reference: PARSEME Shared Task evaluation methodology
"""

import logging
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data.tokenization import align_predictions_to_words
from src.utils.metrics import compute_mwe_metrics

logger = logging.getLogger(__name__)


def evaluate(
    model,
    eval_loader: DataLoader,
    eval_sentences: List[Dict],
    tokenizer,
    device: torch.device,
    train_mwes: Set[str],
    id_to_label: Dict[int, str],
) -> Dict[str, float]:
    """
    Evaluate MWE detection model with PARSEME-style metrics.

    Args:
        model: The MWE classifier model.
        eval_loader: DataLoader for evaluation data.
        eval_sentences: List of parsed sentence dictionaries (for gold MWEs).
        tokenizer: Tokenizer for word ID alignment.
        device: Torch device.
        train_mwes: Set of training MWE canonical forms (for unseen evaluation).
        id_to_label: Mapping from integer label IDs to string labels.

    Returns:
        Dictionary with evaluation metrics:
        - global_precision, global_recall, global_f1
        - unseen_precision, unseen_recall, unseen_f1
    """
    model.eval()

    all_word_predictions = []
    all_word_labels = []
    sentence_idx = 0

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]

            predictions = torch.argmax(logits, dim=-1).cpu().numpy()
            labels_batch = batch["labels"].numpy()

            batch_size = predictions.shape[0]

            for i in range(batch_size):
                if sentence_idx >= len(eval_sentences):
                    break

                sent = eval_sentences[sentence_idx]
                num_words = len(sent["words"])

                # Re-tokenize to get word_ids for alignment
                tokenized = tokenizer(
                    sent["words"],
                    is_split_into_words=True,
                    max_length=input_ids.shape[1],
                    truncation=True,
                    padding="max_length",
                )
                word_ids = tokenized.word_ids()

                # Align subword predictions to word-level
                word_preds = align_predictions_to_words(
                    predictions=predictions[i].tolist(),
                    word_ids=word_ids,
                    id_to_label=id_to_label,
                )

                # Align subword labels to word-level
                word_golds = align_predictions_to_words(
                    predictions=labels_batch[i].tolist(),
                    word_ids=word_ids,
                    id_to_label=id_to_label,
                )

                # Ensure predictions and labels match sentence length
                word_preds = word_preds[:num_words]
                word_golds = word_golds[:num_words]

                all_word_predictions.append(word_preds)
                all_word_labels.append(word_golds)
                sentence_idx += 1

    # Extract MWE spans from predictions and gold labels
    pred_mwe_spans = []
    gold_mwe_spans = []

    for i in range(len(all_word_predictions)):
        pred_spans = extract_mwe_spans(all_word_predictions[i])
        gold_spans = extract_mwe_spans(all_word_labels[i])

        pred_mwe_spans.append(pred_spans)
        gold_mwe_spans.append(gold_spans)

    # Use gold MWE spans from parsed sentences for more accurate evaluation
    gold_mwe_spans_from_data = []
    for i in range(min(len(eval_sentences), len(all_word_predictions))):
        gold_mwe_spans_from_data.append(eval_sentences[i]["mwe_spans"])

    # Compute MWE-level metrics
    results = compute_mwe_metrics(
        predicted_mwes=pred_mwe_spans,
        gold_mwes=gold_mwe_spans_from_data,
        sentences=eval_sentences[: len(all_word_predictions)],
        train_mwes=train_mwes,
    )

    model.train()
    return results


def extract_mwe_spans(labels: List[str]) -> List[Dict]:
    """
    Extract MWE spans from BIO labels.

    Handles discontinuous MWEs by allowing I-TYPE to continue a previous
    B-TYPE of the same type even across O-labeled gaps.

    Args:
        labels: List of BIO label strings for a sentence.

    Returns:
        List of MWE span dictionaries with 'type' and 'positions'.
    """
    spans = []
    current_mwes = {}  # type -> current span dict

    for i, label in enumerate(labels):
        if label.startswith("B-"):
            mwe_type = label[2:]
            # Close any existing span of this type
            if mwe_type in current_mwes:
                spans.append(current_mwes[mwe_type])
            # Start new span
            current_mwes[mwe_type] = {"type": mwe_type, "positions": [i]}

        elif label.startswith("I-"):
            mwe_type = label[2:]
            if mwe_type in current_mwes:
                # Continue existing span (handles gaps)
                current_mwes[mwe_type]["positions"].append(i)
            else:
                # I- without preceding B-: start as new span
                current_mwes[mwe_type] = {"type": mwe_type, "positions": [i]}

    # Flush remaining open spans
    for span in current_mwes.values():
        spans.append(span)

    # Convert positions to tuples for hashability
    for span in spans:
        span["positions"] = tuple(span["positions"])

    return spans


def export_predictions_to_cupt(
    sentences: List[Dict],
    predictions: List[List[str]],
    output_path: str,
):
    """
    Export predictions back to .cupt format for evaluation with
    the official PARSEME evaluation script.

    Args:
        sentences: List of parsed sentence dictionaries.
        predictions: List of BIO label lists (one per sentence).
        output_path: Output file path.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "# global.columns = ID FORM LEMMA UPOS XPOS FEATS "
            "HEAD DEPREL DEPS MISC PARSEME:MWE\n"
        )

        for sent_idx, (sent, preds) in enumerate(zip(sentences, predictions)):
            # Convert BIO predictions back to PARSEME format
            mwe_spans = extract_mwe_spans(preds)
            mwe_annotations = ["*"] * len(sent["words"])

            for mwe_id, span in enumerate(mwe_spans, start=1):
                for j, pos in enumerate(span["positions"]):
                    if pos < len(mwe_annotations):
                        if j == 0:
                            # First token: N:TYPE
                            annotation = f"{mwe_id}:{span['type']}"
                        else:
                            # Continuation: N
                            annotation = str(mwe_id)

                        if mwe_annotations[pos] == "*":
                            mwe_annotations[pos] = annotation
                        else:
                            mwe_annotations[pos] += f";{annotation}"

            for tok_idx, (word, annotation) in enumerate(
                zip(sent["words"], mwe_annotations)
            ):
                lemma = sent.get("lemmas", ["_"] * len(sent["words"]))[tok_idx]
                # Write minimal cupt format
                f.write(
                    f"{tok_idx + 1}\t{word}\t{lemma}\t_\t_\t_\t_\t_\t_\t_"
                    f"\t{annotation}\n"
                )

            f.write("\n")  # Sentence separator
