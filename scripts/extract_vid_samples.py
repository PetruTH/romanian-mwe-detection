#!/usr/bin/env python3
"""
Extract all sentences containing VID (Verbal Idiom) annotations
from Romanian PARSEME 1.2 and 2.0 datasets.

Outputs:
  - vid_samples.csv       : sentence text, VID tokens, source file info
  - vid_samples.cupt      : raw .cupt blocks (for re-use in PARSEME tools)
  - Summary stats printed to stdout

Usage:
    python scripts/extract_vid_samples.py
    python scripts/extract_vid_samples.py --output_dir outputs/vid_samples
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Romanian .cupt files for PARSEME 1.2 and 2.0 (gold annotations only)
RO_CUPT_FILES = {
    "1.2": {
        "train": PROJECT_ROOT / "data" / "raw" / "sharedtask-data" / "1.2" / "RO" / "train.cupt",
        "dev":   PROJECT_ROOT / "data" / "raw" / "sharedtask-data" / "1.2" / "RO" / "dev.cupt",
        "test":  PROJECT_ROOT / "data" / "raw" / "sharedtask-data" / "1.2" / "RO" / "test.cupt",
    },
    "2.0": {
        "train": PROJECT_ROOT / "data" / "raw" / "sharedtask-data" / "2.0" / "subtask1" / "RO" / "train.cupt",
        "dev":   PROJECT_ROOT / "data" / "raw" / "sharedtask-data" / "2.0" / "subtask1" / "RO" / "dev.cupt",
    },
}


def parse_cupt_sentences(filepath: str) -> List[Dict]:
    """
    Parse a .cupt file into sentence blocks.
    Returns list of dicts with raw lines, words, and MWE annotations.
    """
    sentences = []
    current_lines = []   # raw lines (comments + tokens)
    current_tokens = []  # parsed token rows

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if line == "":
                if current_tokens:
                    sentences.append({
                        "raw_lines": current_lines,
                        "tokens": current_tokens,
                    })
                    current_lines = []
                    current_tokens = []
                continue

            current_lines.append(line)

            if line.startswith("#"):
                continue

            fields = line.split("\t")
            if len(fields) < 11:
                continue

            token_id = fields[0]
            if "-" in token_id or "." in token_id:
                continue

            current_tokens.append({
                "id": token_id,
                "form": fields[1],
                "lemma": fields[2],
                "upos": fields[3],
                "mwe": fields[10],
            })

    # last sentence
    if current_tokens:
        sentences.append({
            "raw_lines": current_lines,
            "tokens": current_tokens,
        })

    return sentences


def extract_vid_info(tokens: List[Dict]) -> List[Dict]:
    """
    Extract VID MWE spans from a sentence's tokens.
    Returns list of VID spans, each with type, token indices, and words.
    """
    # Map MWE id -> {type, positions, words, lemmas}
    mwes = {}
    for tok in tokens:
        mwe_col = tok["mwe"]
        if mwe_col == "*" or mwe_col == "_":
            continue
        # Can have multiple annotations: "1:VID;2:IRV"
        for part in mwe_col.split(";"):
            part = part.strip()
            if ":" in part:
                mwe_id, mwe_type = part.split(":", 1)
                if mwe_id not in mwes:
                    mwes[mwe_id] = {"type": mwe_type, "words": [], "lemmas": []}
                mwes[mwe_id]["words"].append(tok["form"])
                mwes[mwe_id]["lemmas"].append(tok["lemma"])
            else:
                # Continuation token (just the MWE id number)
                mwe_id = part
                if mwe_id in mwes:
                    mwes[mwe_id]["words"].append(tok["form"])
                    mwes[mwe_id]["lemmas"].append(tok["lemma"])

    return [v for v in mwes.values() if v["type"] == "VID"]


def get_sentence_text(tokens: List[Dict]) -> str:
    return " ".join(t["form"] for t in tokens)


def main():
    parser = argparse.ArgumentParser(description="Extract VID samples from Romanian PARSEME 1.2 & 2.0")
    parser.add_argument(
        "--output_dir", type=str,
        default=str(PROJECT_ROOT / "outputs" / "vid_samples"),
        help="Directory to write output files",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "vid_samples.csv")
    cupt_path = os.path.join(args.output_dir, "vid_samples.cupt")

    all_rows = []
    total_sentences = 0
    total_vid_sentences = 0
    total_vid_spans = 0

    print("=" * 70)
    print("Extracting VID samples from Romanian PARSEME 1.2 & 2.0")
    print("=" * 70)

    for version, splits in sorted(RO_CUPT_FILES.items()):
        print(f"\n--- PARSEME {version} ---")
        for split_name, filepath in sorted(splits.items()):
            if not filepath.exists():
                print(f"  [{split_name}] SKIPPED — file not found: {filepath}")
                continue

            sentences = parse_cupt_sentences(str(filepath))
            vid_sentences = []

            for sent in sentences:
                vid_spans = extract_vid_info(sent["tokens"])
                if vid_spans:
                    sent_text = get_sentence_text(sent["tokens"])
                    vid_sentences.append({
                        "sentence": sent,
                        "vid_spans": vid_spans,
                        "text": sent_text,
                    })
                    for vs in vid_spans:
                        all_rows.append({
                            "version": version,
                            "split": split_name,
                            "sentence": sent_text,
                            "vid_expression": " ".join(vs["words"]),
                            "vid_lemmas": " ".join(vs["lemmas"]),
                        })

            n_vid = len(vid_sentences)
            n_spans = sum(len(v["vid_spans"]) for v in vid_sentences)
            total_sentences += len(sentences)
            total_vid_sentences += n_vid
            total_vid_spans += n_spans

            print(f"  [{split_name}] {len(sentences)} sentences — "
                  f"{n_vid} with VID ({n_spans} VID spans)")

    # Write CSV
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "split", "sentence", "vid_expression", "vid_lemmas"])
        writer.writeheader()
        writer.writerows(all_rows)

    # Write .cupt (raw sentence blocks that contain VID)
    with open(cupt_path, "w", encoding="utf-8") as f:
        for version, splits in sorted(RO_CUPT_FILES.items()):
            for split_name, filepath in sorted(splits.items()):
                if not filepath.exists():
                    continue
                sentences = parse_cupt_sentences(str(filepath))
                for sent in sentences:
                    vid_spans = extract_vid_info(sent["tokens"])
                    if vid_spans:
                        f.write(f"# source = PARSEME {version} / {split_name}\n")
                        for line in sent["raw_lines"]:
                            f.write(line + "\n")
                        f.write("\n")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Total sentences scanned:   {total_sentences}")
    print(f"  Sentences with VID:        {total_vid_sentences}")
    print(f"  Total VID spans:           {total_vid_spans}")
    print(f"  Unique VID expressions:    {len(set(r['vid_expression'] for r in all_rows))}")
    print(f"  Unique VID lemma combos:   {len(set(r['vid_lemmas'] for r in all_rows))}")
    print(f"\nOutput files:")
    print(f"  CSV:  {csv_path}")
    print(f"  CUPT: {cupt_path}")


if __name__ == "__main__":
    main()
