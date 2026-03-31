"""
Tokenization utilities for aligning BERT subword tokens with word-level labels.

When BERT tokenizes a word into multiple subword tokens, we need to align the
word-level MWE labels with the subword tokens. Following the standard BERT
sequence tagging procedure:
- The first subword of each word receives the word's label
- Subsequent subwords receive -100 (ignored in cross-entropy loss)
"""

from typing import List, Optional, Dict

from transformers import PreTrainedTokenizer


def tokenize_and_align_labels(
    words: List[str],
    labels: List[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 256,
    label_to_id: Optional[Dict[str, int]] = None,
    label_all_tokens: bool = False,
) -> dict:
    """
    Tokenize words using a subword tokenizer and align labels.

    Args:
        words: List of word tokens from the original sentence.
        labels: List of BIO labels corresponding to each word.
        tokenizer: HuggingFace pretrained tokenizer.
        max_length: Maximum sequence length (including special tokens).
        label_to_id: Mapping from label strings to integer IDs.
        label_all_tokens: If True, label all subword tokens (not just first).

    Returns:
        Dictionary with input_ids, attention_mask, labels, and word_ids.
    """
    tokenized_inputs = tokenizer(
        words,
        is_split_into_words=True,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    word_ids = tokenized_inputs.word_ids()
    aligned_labels = []
    previous_word_idx = None

    for word_idx in word_ids:
        if word_idx is None:
            # Special tokens ([CLS], [SEP], <s>, </s>, [PAD]) get -100
            aligned_labels.append(-100)
        elif word_idx != previous_word_idx:
            # First subword of a new word gets the word's label
            if word_idx < len(labels):
                label = labels[word_idx]
                if label_to_id is not None:
                    aligned_labels.append(label_to_id.get(label, 0))
                else:
                    aligned_labels.append(label)
            else:
                aligned_labels.append(-100)
        else:
            # Subsequent subwords of the same word
            if label_all_tokens and word_idx < len(labels):
                label = labels[word_idx]
                if label_to_id is not None:
                    aligned_labels.append(label_to_id.get(label, 0))
                else:
                    aligned_labels.append(label)
            else:
                aligned_labels.append(-100)
        previous_word_idx = word_idx

    tokenized_inputs["labels"] = aligned_labels
    tokenized_inputs["word_ids_list"] = word_ids

    return tokenized_inputs


def align_predictions_to_words(
    predictions: List[int],
    word_ids: List[Optional[int]],
    id_to_label: Dict[int, str],
) -> List[str]:
    """
    Align subword-level predictions back to word-level predictions.

    Takes the prediction of the first subword for each word.

    Args:
        predictions: List of predicted label IDs for each subword position.
        word_ids: List of word indices for each subword position.
        id_to_label: Mapping from integer IDs to label strings.

    Returns:
        List of predicted labels, one per original word.
    """
    word_predictions = []
    previous_word_idx = None

    for pred, word_idx in zip(predictions, word_ids):
        if word_idx is None:
            continue
        if word_idx != previous_word_idx:
            word_predictions.append(id_to_label.get(pred, "O"))
        previous_word_idx = word_idx

    return word_predictions
