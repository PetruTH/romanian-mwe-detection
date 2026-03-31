"""
Estimate tokens in vid_samples.csv and preview the system prompt that
vid_simplification_pipeline.py would send to each LLM.

Usage:
    python scripts/estimate_vid_tokens.py
    python scripts/estimate_vid_tokens.py --tiktoken   # use tiktoken for accurate GPT counts
"""

import argparse
import csv
import sys
from pathlib import Path

CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "outputs" / "vid_samples" / "vid_samples.csv"
)

# ── heuristic estimator (no dependencies) ────────────────────────────────
CHARS_PER_TOKEN_RO = 3.5  # Romanian text with diacritics


def approx_tokens(text: str) -> int:
    """Quick char-based estimate (~3.5 chars/token for Romanian)."""
    return int(len(text) / CHARS_PER_TOKEN_RO)


# ── tiktoken estimator (optional) ───────────────────────────────────────

def tiktoken_count(text: str, model: str = "gpt-4o-mini") -> int:
    import tiktoken
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))


# ── system prompt (mirrors vid_simplification_pipeline.py) ───────────────

SYSTEM_PROMPT = (
    "Ești un asistent lingvistic expert în limba română. "
    "Sarcina ta este să sugerezi variante mai simple sau mai transparente "
    "pentru expresiile verbale idiomatice (MWE) din propozițiile date.\n\n"
    "Răspunde în format JSON cu câmpurile:\n"
    '  "simplified_sentence" — propoziția rescrisă fără expresia idiomatică\n'
    '  "replacement_text"   — cuvântul/cuvintele simple care înlocuiesc MWE-ul\n'
    '  "explanation"        — de ce varianta ta este mai ușor de înțeles'
)


def build_user_prompt(sentence: str, vid_expression: str, vid_lemmas: str) -> str:
    return (
        f"Propoziția: «{sentence}»\n"
        f"Expresia idiomatică identificată: «{vid_expression}» "
        f"(lema: «{vid_lemmas}»)\n\n"
        "Sugerează o alternativă mai simplă pentru expresia idiomatică, "
        "rescrie propoziția folosind alternativa, și explică pe scurt."
    )


def full_prompt_text(row: dict) -> str:
    user = build_user_prompt(row["sentence"], row["vid_expression"], row["vid_lemmas"])
    return SYSTEM_PROMPT + "\n" + user


# ── main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Estimate tokens in vid_samples.csv")
    parser.add_argument("--tiktoken", action="store_true", help="Use tiktoken for accurate GPT token counts")
    parser.add_argument("--csv", type=str, default=str(CSV_PATH), help="Path to CSV")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    count_fn = tiktoken_count if args.tiktoken else approx_tokens
    method = "tiktoken (gpt-4o-mini)" if args.tiktoken else "heuristic (~3.5 chars/token)"

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    raw_text = csv_path.read_text(encoding="utf-8")

    # Per-row stats
    row_tokens = [count_fn(full_prompt_text(r)) for r in rows]

    print("=" * 60)
    print("TOKEN ESTIMATION REPORT")
    print(f"Method: {method}")
    print("=" * 60)
    print(f"CSV file:                   {csv_path.name}")
    print(f"File size:                  {csv_path.stat().st_size:,} bytes")
    print(f"Number of MWE samples:      {len(rows):,}")
    print(f"Raw CSV tokens:             ~{count_fn(raw_text):,}")
    print("-" * 60)
    print(f"System prompt tokens:       ~{count_fn(SYSTEM_PROMPT):,}")
    print(f"Per-row prompt tokens (avg): ~{sum(row_tokens) // len(row_tokens):,}")
    print(f"Per-row prompt tokens (min): ~{min(row_tokens):,}")
    print(f"Per-row prompt tokens (max): ~{max(row_tokens):,}")
    print(f"Total prompt tokens (all):   ~{sum(row_tokens):,}")
    print("-" * 60)

    # Cost estimate (gpt-4o-mini pricing as reference)
    INPUT_COST = 0.15 / 1_000_000    # $0.15 per 1M input tokens
    OUTPUT_COST = 0.60 / 1_000_000   # $0.60 per 1M output tokens
    est_output_tokens_per_row = 150  # ~150 tokens for a JSON response
    total_input = sum(row_tokens)
    total_output = len(rows) * est_output_tokens_per_row

    print("COST ESTIMATE (gpt-4o-mini)")
    print(f"  Input:  ~{total_input:,} tokens  → ${total_input * INPUT_COST:.3f}")
    print(f"  Output: ~{total_output:,} tokens → ${total_output * OUTPUT_COST:.3f}")
    print(f"  Total:                      → ${total_input * INPUT_COST + total_output * OUTPUT_COST:.3f}")
    print("=" * 60)

    # Show sample prompt
    print("\n📝 SAMPLE PROMPT (row 0):")
    print("-" * 60)
    print(f"[system]\n{SYSTEM_PROMPT}\n")
    print(f"[user]\n{build_user_prompt(rows[0]['sentence'], rows[0]['vid_expression'], rows[0]['vid_lemmas'])}")


if __name__ == "__main__":
    main()
