#!/usr/bin/env python3
"""
MWE Detection Prediction Script using RoBERT model.

Accepts a string, a .txt file, or a folder path as input.
For folders, recursively processes all .txt files in all subdirectories.

Usage:
    # Single sentence
    python run_robert_prediction.py --text "Maria se uită la televizor."

    # Single .txt file
    python run_robert_prediction.py path/to/file.txt

    # Folder (recursive)
    python run_robert_prediction.py path/to/folder/

    # Custom model directory
    python run_robert_prediction.py path/to/folder/ --model_dir path/to/model

    # Custom output CSV
    python run_robert_prediction.py path/to/folder/ --output results.csv
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Ensure project root is on sys.path (scripts/scripts -> scripts -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoTokenizer

from src.models.mwe_classifier import MWEClassifier
from src.data.dataset import LABEL_TO_ID, ID_TO_LABEL
from src.data.preprocessing import normalize_romanian_diacritics, clean_text
from src.data.tokenization import align_predictions_to_words
from src.training.evaluate import extract_mwe_spans


def load_model(model_dir: str, device: torch.device, tokenizer_dir: str = None):
    """Load tokenizer and model from checkpoint directory.

    Args:
        model_dir: Directory containing model.pt (or path to model.pt itself).
        tokenizer_dir: Directory containing tokenizer files. If None, tries
                       model_dir, then model_dir/tokenizer.
    """
    model_dir = Path(model_dir)

    # Resolve model.pt path
    if model_dir.is_file() and model_dir.name == "model.pt":
        state_dict_path = model_dir
        model_dir = model_dir.parent
    else:
        state_dict_path = model_dir / "model.pt"

    if not state_dict_path.exists():
        print(f"ERROR: model.pt not found at {state_dict_path}")
        sys.exit(1)

    # Resolve tokenizer path
    if tokenizer_dir:
        tok_path = Path(tokenizer_dir)
    elif (model_dir / "tokenizer_config.json").exists():
        tok_path = model_dir
    elif (model_dir / "tokenizer").is_dir():
        tok_path = model_dir / "tokenizer"
    else:
        tok_path = model_dir

    print(f"  Tokenizer: {tok_path}")
    print(f"  Model weights: {state_dict_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    model = MWEClassifier(
        model_name="readerbench/RoBERT-base",
        num_labels=len(LABEL_TO_ID),
        use_lateral_inhibition=False,
        use_adversarial=False,
        dropout_rate=0.1,
        label_smoothing=0.0,
    )

    model.load_state_dict(torch.load(str(state_dict_path), map_location=device))
    model.to(device)
    model.eval()
    return tokenizer, model


def predict_sentence(
    words: List[str],
    tokenizer,
    model,
    device: torch.device,
) -> Tuple[List[str], List[Dict]]:
    """Run MWE detection on a single tokenized sentence (list of words)."""
    if not words:
        return [], []

    tokenized = tokenizer(
        words,
        is_split_into_words=True,
        max_length=256,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    logits = outputs["logits"]
    predictions = torch.argmax(logits, dim=-1).cpu().numpy()[0]

    word_ids = tokenized.word_ids()
    word_labels = align_predictions_to_words(
        predictions=predictions.tolist(),
        word_ids=word_ids,
        id_to_label=ID_TO_LABEL,
    )
    word_labels = word_labels[: len(words)]
    mwe_spans = extract_mwe_spans(word_labels)
    return word_labels, mwe_spans


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using punctuation-based heuristics.
    Handles Romanian text with common abbreviations.
    """
    text = clean_text(text)
    text = normalize_romanian_diacritics(text)
    if not text:
        return []

    # Split on sentence-ending punctuation followed by whitespace and uppercase
    # or end of string. Keeps the delimiter with the preceding sentence.
    sentences = re.split(r'(?<=[.!?…»"])\s+(?=[A-ZĂÂÎȘȚ„«])', text)

    # Also split on newlines that separate paragraphs
    expanded = []
    for s in sentences:
        parts = re.split(r'\n\s*\n', s)
        expanded.extend(parts)

    # Clean up and filter empty
    result = []
    for s in expanded:
        s = s.strip()
        if s:
            result.append(s)
    return result


def tokenize_sentence(sentence: str) -> List[str]:
    """Simple whitespace + punctuation tokenization for a sentence."""
    sentence = normalize_romanian_diacritics(sentence)
    # Split on whitespace, then separate trailing/leading punctuation
    raw_tokens = sentence.split()
    words = []
    for token in raw_tokens:
        # Split punctuation that is attached to words
        # E.g., "televizor." -> ["televizor", "."]
        # But keep hyphenated words and apostrophes: "și-a", "s-au"
        parts = re.findall(r"[A-Za-zĂÂÎȘȚăâîșțÃãÉéÓóÚú\-']+|[^\s\w]", token)
        if parts:
            words.extend(parts)
        else:
            words.append(token)
    return words


def format_mwe_result(words: List[str], spans: List[Dict]) -> str:
    """Format detected MWEs as a readable string."""
    if not spans:
        return "No MWE"
    mwe_parts = []
    for span in spans:
        mwe_words = " ".join(words[p] for p in span["positions"] if p < len(words))
        mwe_parts.append(f"[{span['type']}] \"{mwe_words}\"")
    return " | ".join(mwe_parts)


def process_text(
    text: str,
    tokenizer,
    model,
    device: torch.device,
    source_file: str = "<stdin>",
) -> List[Dict]:
    """Process a text string: split into sentences and predict each."""
    sentences = split_sentences(text)
    results = []
    for idx, sentence in enumerate(sentences):
        words = tokenize_sentence(sentence)
        if not words:
            continue
        _, spans = predict_sentence(words, tokenizer, model, device)
        has_mwe = len(spans) > 0
        mwe_str = format_mwe_result(words, spans)
        results.append({
            "source_file": source_file,
            "sentence_index": idx,
            "sentence": sentence,
            "has_mwe": has_mwe,
            "mwe_detected": mwe_str,
        })
    return results


def process_file(
    file_path: str,
    tokenizer,
    model,
    device: torch.device,
) -> List[Dict]:
    """Read a .txt file and process its content."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return process_text(text, tokenizer, model, device, source_file=file_path)


def process_folder(
    folder_path: str,
    tokenizer,
    model,
    device: torch.device,
) -> List[Dict]:
    """Recursively find all .txt files in folder and process them."""
    all_results = []
    txt_files = sorted(Path(folder_path).rglob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {folder_path}")
        return all_results

    print(f"Found {len(txt_files)} .txt file(s) in {folder_path}")
    for file_path in txt_files:
        print(f"  Processing: {file_path}")
        results = process_file(str(file_path), tokenizer, model, device)
        all_results.extend(results)
    return all_results


def dedup_results(results: List[Dict]) -> List[Dict]:
    """Deduplicate results by sentence text, keeping the first occurrence."""
    seen = set()
    deduped = []
    for r in results:
        key = r["sentence"].strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    return deduped


def save_results_csv(results: List[Dict], output_path: str):
    """Save results to a CSV file."""
    if not results:
        print("No results to save.")
        return

    fieldnames = ["source_file", "sentence_index", "sentence", "has_mwe", "mwe_detected"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to: {output_path}")


def print_results(results: List[Dict]):
    """Print results to console."""
    current_file = None
    for r in results:
        if r["source_file"] != current_file:
            current_file = r["source_file"]
            print(f"\n{'='*70}")
            print(f"  File: {current_file}")
            print(f"{'='*70}")

        mwe_marker = "MWE" if r["has_mwe"] else "   "
        print(f"\n  [{r['sentence_index']:3d}] [{mwe_marker}] {r['sentence'][:100]}")
        if r["has_mwe"]:
            print(f"         -> {r['mwe_detected']}")


def main():
    parser = argparse.ArgumentParser(
        description="RoBERT MWE Detection — predict MWEs in Romanian text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python run_robert_prediction.py --text "Maria se uită la televizor."
  python run_robert_prediction.py path/to/file.txt
  python run_robert_prediction.py path/to/folder/
  python run_robert_prediction.py path/to/folder/ --output results.csv
""",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to a .txt file or a folder containing .txt files",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="A single sentence or text string to analyze",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=str(PROJECT_ROOT / "scripts" / "scripts"),
        help="Directory containing model.pt (or path to model.pt itself)",
    )
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default=None,
        help="Directory containing tokenizer files (default: auto-detect from model_dir)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file path (if not set, prints to console)",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Deduplicate results by sentence text (useful for folders with repeated content)",
    )

    args = parser.parse_args()

    if args.path is None and args.text is None:
        parser.error("Provide either a path (file/folder) or --text 'sentence'")

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from: {args.model_dir}")
    print(f"Device: {device}")
    tokenizer, model = load_model(args.model_dir, device, tokenizer_dir=args.tokenizer_dir)
    print("Model loaded successfully.\n")

    results = []

    if args.text:
        # Process a single text string
        results = process_text(args.text, tokenizer, model, device)
    elif args.path:
        target = Path(args.path)
        if target.is_file() and target.suffix == ".txt":
            print(f"Processing file: {target}")
            results = process_file(str(target), tokenizer, model, device)
        elif target.is_dir():
            results = process_folder(str(target), tokenizer, model, device)
        else:
            parser.error(f"Path is not a .txt file or directory: {args.path}")

    # Output
    if args.dedup:
        raw_count = len(results)
        results = dedup_results(results)
        print(f"\nDedup: {raw_count} → {len(results)} unique sentences "
              f"({raw_count - len(results)} duplicates removed)")

    print_results(results)

    if args.output:
        save_results_csv(results, args.output)
    else:
        # Auto-save CSV alongside the script
        default_output = str(PROJECT_ROOT / "mwe_predictions.csv")
        save_results_csv(results, default_output)

    # Summary
    total = len(results)
    mwe_count = sum(1 for r in results if r["has_mwe"])
    print(f"\nSummary: {mwe_count}/{total} sentences contain MWEs")


if __name__ == "__main__":
    main()
