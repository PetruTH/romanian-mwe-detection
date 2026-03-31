"""
Evaluate the trained RoBERT MWE detection model at SENTENCE-LEVEL,
producing the same metrics as generateDexonlineResultsOptimParalelV3.py
for a fair comparison.

The model was trained to do span-level BIO tagging. We convert its output
to sentence-level binary classification:
  - pred = 1  if the model predicts at least one MWE span in the sentence
  - pred = 0  otherwise
  - gold = 1  if the sentence has at least one gold MWE annotation
  - gold = 0  otherwise

Usage (from the scripts/scripts directory):
    python evaluate_robert_sentence_level.py

Or from project root:
    python scripts/scripts/evaluate_robert_sentence_level.py
"""

import os
import sys
import time
from pathlib import Path

# ── Make project root importable ──────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoTokenizer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report,
)
from tqdm import tqdm

from src.models.mwe_classifier import MWEClassifier
from src.data.dataset import LABEL_TO_ID, ID_TO_LABEL, parse_cupt_file
from src.data.tokenization import align_predictions_to_words
from src.training.evaluate import extract_mwe_spans

# =====================================================
# Config
# =====================================================
MODEL_DIR = str(SCRIPT_DIR / "tokenizer")          # tokenizer files
MODEL_PT  = str(SCRIPT_DIR / "model.pt")             # model weights
TEST_FILE = str(SCRIPT_DIR / "test.cupt")             # Same test file as V3
OUTPUT_FILE = str(SCRIPT_DIR / "predictions_robert_sentence.csv")
BATCH_SIZE = 32
MAX_LENGTH = 256

# =====================================================
# Load model
# =====================================================
def load_model(model_dir: str, model_pt: str, device: torch.device):
    print(f"Loading tokenizer from: {model_dir}")
    print(f"Loading weights from:   {model_pt}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    model = MWEClassifier(
        model_name="readerbench/RoBERT-base",
        num_labels=len(LABEL_TO_ID),
        use_lateral_inhibition=False,
        use_adversarial=False,
        dropout_rate=0.1,
        label_smoothing=0.0,
    )

    model.load_state_dict(torch.load(model_pt, map_location=device))
    model.to(device)
    model.eval()

    print(f"Model loaded on {device}")
    return tokenizer, model


# =====================================================
# Batched prediction
# =====================================================
def predict_batch(batch_sentences, tokenizer, model, device):
    """
    Predict BIO labels for a batch of sentences at once.
    Returns list of word-level label lists.
    """
    batch_words = [s["words"] for s in batch_sentences]

    tokenized = tokenizer(
        batch_words,
        is_split_into_words=True,
        max_length=MAX_LENGTH,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )

    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    logits = outputs["logits"]
    predictions = torch.argmax(logits, dim=-1).cpu().numpy()

    results = []
    for i, sent in enumerate(batch_sentences):
        word_ids = tokenized.word_ids(batch_index=i)
        word_labels = align_predictions_to_words(
            predictions=predictions[i].tolist(),
            word_ids=word_ids,
            id_to_label=ID_TO_LABEL,
        )
        results.append(word_labels[:len(sent["words"])])

    return results


# =====================================================
# Sentence has MWE? (gold)
# =====================================================
def sentence_has_gold_mwe(sentence_dict):
    """Check if parsed sentence has at least one gold MWE span."""
    return len(sentence_dict.get("mwe_spans", [])) > 0


# =====================================================
# Main
# =====================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(MODEL_DIR, MODEL_PT, device)

    # Parse test file using the same parser as training
    print(f"Loading test data from: {TEST_FILE}")
    sentences = parse_cupt_file(TEST_FILE, normalize_diacritics=True)
    print(f"Test sentences: {len(sentences)}")

    y_true = []
    y_pred = []
    rows = []

    t0 = time.time()

    # Process in batches
    for batch_start in tqdm(range(0, len(sentences), BATCH_SIZE), desc="Evaluating"):
        batch = sentences[batch_start : batch_start + BATCH_SIZE]
        batch_labels = predict_batch(batch, tokenizer, model, device)

        for sent, word_labels in zip(batch, batch_labels):
            gold = int(sentence_has_gold_mwe(sent))
            pred_spans = extract_mwe_spans(word_labels)
            pred = int(len(pred_spans) > 0)

            detected_mwes = []
            for span in pred_spans:
                mwe_text = " ".join(
                    sent["words"][p] for p in span["positions"] if p < len(sent["words"])
                )
                detected_mwes.append(f"[{span['type']}] {mwe_text}")

            y_true.append(gold)
            y_pred.append(pred)

            label = "MWE" if pred else "NON-MWE"
            detected_str = " | ".join(detected_mwes) if detected_mwes else ""
            rows.append((label, detected_str))

    elapsed = time.time() - t0

    # Write predictions
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("idx,label,detected_mwe\n")
        for i, (label, detected) in enumerate(rows):
            f.write(f"{i},{label},{detected}\n")

    # Metrics
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)

    print(f"\n{'=' * 50}")
    print(f"  RoBERT MWE Detection — Sentence-Level Results")
    print(f"{'=' * 50}")
    print(f"Test sentences  : {len(sentences)}")
    print(f"Time            : {elapsed:.1f}s ({len(sentences)/elapsed:.1f} sent/s)")
    print(f"Accuracy        : {acc:.4f}")
    print(f"F1              : {f1:.4f}")
    print(f"Precision       : {prec:.4f}")
    print(f"Recall          : {rec:.4f}")
    print(f"\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["NON-MWE", "MWE"]))

    # Count stats
    n_gold_mwe = sum(y_true)
    n_pred_mwe = sum(y_pred)
    print(f"Gold MWE sentences: {n_gold_mwe}/{len(sentences)} ({100*n_gold_mwe/len(sentences):.1f}%)")
    print(f"Pred MWE sentences: {n_pred_mwe}/{len(sentences)} ({100*n_pred_mwe/len(sentences):.1f}%)")


if __name__ == "__main__":
    main()



# ==================================================
#   RoBERT MWE Detection — Sentence-Level Results
# ==================================================
# Test sentences  : 38069
# Time            : 3625.5s (10.5 sent/s)
# Accuracy        : 0.9889
# F1              : 0.9430
# Precision       : 0.9412
# Recall          : 0.9448

# Detailed report:
#               precision    recall  f1-score   support

#      NON-MWE       0.99      0.99      0.99     34358
#          MWE       0.94      0.94      0.94      3711

#     accuracy                           0.99     38069
#    macro avg       0.97      0.97      0.97     38069
# weighted avg       0.99      0.99      0.99     38069

# Gold MWE sentences: 3711/38069 (9.7%)
# Pred MWE sentences: 3725/38069 (9.8%)



