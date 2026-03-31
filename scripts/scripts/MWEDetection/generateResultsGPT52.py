# =====================================================
# GPT-5.2 — MWE Detection via Azure OpenAI (GPT-5.2-gold)
#
# Uses the Azure OpenAI endpoint with DefaultAzureCredential
# to classify Romanian sentences as MWE / NON-MWE.
#
# The prompt asks the model to identify verbal multiword
# expressions (PARSEME categories: VID, IRV, LVC.full,
# LVC.cause) in each sentence.
# =====================================================

import csv
import json
import re
import time
import asyncio
import logging
from pathlib import Path
from dataclasses import dataclass

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report,
)
from tqdm import tqdm

from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

# =====================================================
# Config
# =====================================================
AZURE_OPENAI_ENDPOINT = "REDACTED"
DEPLOYMENT_NAME = "gpt-5.2"
API_VERSION = "2025-01-01-preview"

SUBSET_FILE = "test.cupt"
OUTPUT_FILE = "predictions_gpt52.csv"

# How many requests to run concurrently (threads).
# Tune based on your Azure OpenAI TPM/RPM quota.
MAX_CONCURRENT = 10

# Number of sentences per API call (batching).
# Reduces total calls from N to N/BATCH_SIZE.
BATCH_SIZE = 10

# Retry settings
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

# Temperature for deterministic output
TEMPERATURE = 0.0

# =====================================================
# Azure OpenAI client (DefaultAzureCredential)
# =====================================================
print("Initializing Azure OpenAI client …")
credential = DefaultAzureCredential(exclude_shared_token_cache_credential=True)
token_provider = get_bearer_token_provider(
    credential, "https://cognitiveservices.azure.com/.default"
)

client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    azure_ad_token_provider=token_provider,
    api_version=API_VERSION,
)
print(f"  Endpoint   : {AZURE_OPENAI_ENDPOINT}")
print(f"  Deployment : {DEPLOYMENT_NAME}")
print(f"  API version: {API_VERSION}")

# =====================================================
# System prompt
# =====================================================
# --- Single-sentence system prompt (kept for reference / fallback) ---
SYSTEM_PROMPT_SINGLE = """\
You are an expert linguist specializing in Romanian verbal multiword expressions (MWEs).

Your task: given a Romanian sentence, determine whether it contains at least one **verbal MWE**.

Verbal MWE categories (PARSEME Shared Task):
- **VID** (Verbal Idiom): verb + complement whose meaning is non-compositional. E.g. "a avea loc", "a lua parte", "a pune în vedere", "a da de gol".
- **IRV** (Inherently Reflexive Verb): a verb that either (a) CANNOT be used without the reflexive clitic se/și, OR (b) has a DIFFERENT meaning without the clitic. This is an MWE. E.g. "a se gândi" (cannot drop "se"), "a se naște", "a se afla", "a se ridica" ("a ridica" = to lift something, but "a se ridica" = to rise — meaning changes), "a se întoarce" ("a întoarce" = to turn sth, "a se întoarce" = to return), "a și-o lua la sănătoasa".
- **LVC.full** (Light Verb Construction — full): a light verb + predicative noun where the noun carries the core meaning. E.g. "a lua o decizie", "a face o plimbare", "a pune o întrebare".
- **LVC.cause** (Light Verb Construction — causative): a causative light verb construction. E.g. "a pune în vânzare", "a pune la dispoziție".

CRITICAL — IRV vs. Passive Reflexive:
- **IRV = MWE**: if removing "se" makes the verb ungrammatical OR changes the meaning, it IS an IRV (MWE). Examples: "a se ridica" (to rise), "a se gândi" (to think), "a se naște" (to be born), "a se afla" (to be located), "a se teme" (to fear), "a se întoarce" (to return).
- **Passive reflexive = NOT MWE**: "se" is only used to form passive voice — the verb keeps its active meaning but the subject becomes the patient. Examples: "se construiește un pod" (= un pod este construit), "se organizează cursuri" (= cursuri sunt organizate), "se execută lucrări".
- When in doubt, ask: does the verb exist without "se" with the SAME meaning? If NO → IRV (MWE). If YES and "se" merely makes it passive → NOT MWE.

Other distinctions:
- Common verb+object combinations with literal meaning ("mănâncă pâine", "citește cartea") are NOT MWEs.
- Only VERBAL MWEs count — nominal or adjectival MWEs do not count.

Respond with EXACTLY one line in this format:
LABEL: MWE or NON-MWE
If MWE, add on the same line after a pipe: | DETECTED: <the MWE text>

Examples:
- Input: "Aici a avut loc o bătaie ca-n filme."  →  LABEL: MWE | DETECTED: a avut loc
- Input: "Informații se pot obține la telefon."  →  LABEL: NON-MWE
- Input: "El s-a gândit mult la problema asta."  →  LABEL: MWE | DETECTED: s-a gândit
- Input: "Comisia a luat act de rezultate."  →  LABEL: MWE | DETECTED: a luat act
- Input: "Balonul a început a se ridica."  →  LABEL: MWE | DETECTED: a se ridica
- Input: "Se organizează cursuri de vară."  →  LABEL: NON-MWE
"""

# --- Batched system prompt (for BATCH_SIZE sentences per call) ---
SYSTEM_PROMPT = """\
You are an expert linguist specializing in Romanian verbal multiword expressions (MWEs).

You will receive MULTIPLE Romanian sentences, each on its own line prefixed with its index (e.g. "[1] …").
For EACH sentence, determine whether it contains at least one **verbal MWE**.

Verbal MWE categories (PARSEME Shared Task):
- **VID** (Verbal Idiom): verb + complement whose meaning is non-compositional. E.g. "a avea loc", "a lua parte", "a pune în vedere", "a da de gol".
- **IRV** (Inherently Reflexive Verb): a verb that either (a) CANNOT be used without the reflexive clitic se/și, OR (b) has a DIFFERENT meaning without the clitic. This is an MWE. E.g. "a se gândi" (cannot drop "se"), "a se naște", "a se afla", "a se ridica" ("a ridica" = to lift something, but "a se ridica" = to rise — meaning changes), "a se întoarce" ("a întoarce" = to turn sth, "a se întoarce" = to return), "a și-o lua la sănătoasa".
- **LVC.full** (Light Verb Construction — full): a light verb + predicative noun where the noun carries the core meaning. E.g. "a lua o decizie", "a face o plimbare", "a pune o întrebare".
- **LVC.cause** (Light Verb Construction — causative): a causative light verb construction. E.g. "a pune în vânzare", "a pune la dispoziție".

CRITICAL — IRV vs. Passive Reflexive:
- **IRV = MWE**: if removing "se" makes the verb ungrammatical OR changes the meaning, it IS an IRV (MWE). Examples: "a se ridica" (to rise), "a se gândi" (to think), "a se naște" (to be born), "a se afla" (to be located), "a se teme" (to fear), "a se întoarce" (to return).
- **Passive reflexive = NOT MWE**: "se" is only used to form passive voice — the verb keeps its active meaning but the subject becomes the patient. Examples: "se construiește un pod" (= un pod este construit), "se organizează cursuri" (= cursuri sunt organizate), "se execută lucrări".
- When in doubt, ask: does the verb exist without "se" with the SAME meaning? If NO → IRV (MWE). If YES and "se" merely makes it passive → NOT MWE.

Other distinctions:
- Common verb+object combinations with literal meaning ("mănâncă pâine", "citește cartea") are NOT MWEs.
- Only VERBAL MWEs count — nominal or adjectival MWEs do not count.

For EACH sentence output EXACTLY one line in this format:
[index] LABEL: MWE | DETECTED: <the MWE text>
or
[index] LABEL: NON-MWE

You MUST output exactly one line per input sentence, in the same order.

Example input:
[1] Aici a avut loc o bătaie ca-n filme.
[2] Informații se pot obține la telefon.
[3] El s-a gândit mult la problema asta.
[4] Balonul a început a se ridica.
[5] Se organizează cursuri de vară.

Example output:
[1] LABEL: MWE | DETECTED: a avut loc
[2] LABEL: NON-MWE
[3] LABEL: MWE | DETECTED: s-a gândit
[4] LABEL: MWE | DETECTED: a se ridica
[5] LABEL: NON-MWE
"""

# =====================================================
# Load evaluation subset (CUPT format)
# =====================================================
def load_subset(filepath):
    sentences = []
    tokens = []
    vids = []
    sent_id = None

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                if tokens:
                    sentences.append((sent_id, tokens, vids))
                    tokens, vids = [], []
                    sent_id = None
                continue

            if line.startswith("#"):
                if line.startswith("# source_sent_id"):
                    sent_id = line.split()[-1]
                continue

            parts = line.split("\t")
            tokens.append(parts[1])
            vids.append(parts[-1])

    if tokens:
        sentences.append((sent_id, tokens, vids))

    return sentences


# =====================================================
# Gold label
# =====================================================
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*") and any(ch.isdigit() for ch in v):
            return True
    return False


# =====================================================
# Parse GPT response
# =====================================================
def parse_response(text: str) -> tuple[int, str]:
    """
    Parse the model response into (pred, detected_mwe).
    Returns (1, "detected text") for MWE, (0, "") for NON-MWE.
    """
    text = text.strip()

    # Try to find "LABEL: MWE" or "LABEL: NON-MWE"
    if "LABEL:" in text.upper():
        after_label = text.split(":", 1)[1].strip() if ":" in text else text
    else:
        after_label = text

    # Check for MWE (but not NON-MWE first)
    upper = after_label.upper()
    if "NON-MWE" in upper or "NON_MWE" in upper or "NONMWE" in upper:
        return 0, ""

    if "MWE" in upper:
        detected = ""
        if "|" in after_label:
            parts = after_label.split("|", 1)
            detected_part = parts[1].strip()
            # Remove "DETECTED:" prefix
            if ":" in detected_part:
                detected = detected_part.split(":", 1)[1].strip()
            else:
                detected = detected_part
        return 1, detected

    # Fallback: look for keywords
    lower = text.lower()
    if any(kw in lower for kw in ["is an mwe", "contains a", "verbal idiom",
                                    "inherently reflexive", "light verb"]):
        return 1, ""

    # Default to NON-MWE
    return 0, ""


# =====================================================
# Call Azure OpenAI for a BATCH of sentences
# =====================================================
def classify_batch(indexed_sentences: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """
    Send a batch of (local_index, sentence_text) to GPT.
    Returns list of (pred, detected_mwe) in the SAME order.
    """
    # Build the numbered user prompt
    user_lines = []
    for idx, text in indexed_sentences:
        user_lines.append(f"[{idx}] {text}")
    user_prompt = "\n".join(user_lines)

    # Allow enough tokens for the response (~30 tokens per sentence)
    # max_tokens = max(150, 30 * len(indexed_sentences))

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=TEMPERATURE,
                # max_tokens=max_tokens,
            )
            reply = response.choices[0].message.content
            return parse_batch_response(reply, len(indexed_sentences))

        except Exception as e:
            error_str = str(e)
            if attempt < MAX_RETRIES - 1:
                if "429" in error_str or "rate" in error_str.lower():
                    wait = RETRY_DELAY * (2 ** attempt)
                    time.sleep(wait)
                    continue
                elif "500" in error_str or "503" in error_str:
                    time.sleep(RETRY_DELAY)
                    continue
                else:
                    logging.warning(f"API error (attempt {attempt+1}): {error_str[:200]}")
                    time.sleep(RETRY_DELAY)
                    continue
            else:
                logging.error(f"Failed after {MAX_RETRIES} attempts: {error_str[:200]}")
                # Default all to NON-MWE on failure
                return [(0, "")] * len(indexed_sentences)


# =====================================================
# Parse batched GPT response
# =====================================================
def parse_batch_response(text: str, expected_count: int) -> list[tuple[int, str]]:
    """
    Parse a multi-line response where each line is:
      [index] LABEL: MWE | DETECTED: ... 
    or
      [index] LABEL: NON-MWE
    Returns list of (pred, detected) in index order.
    """
    results = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        # Extract [index] prefix
        idx_match = re.match(r"\[(\d+)\]", line)
        if idx_match:
            idx = int(idx_match.group(1))
            rest = line[idx_match.end():].strip()
        else:
            # If no index found, skip (shouldn't happen)
            continue

        # Re-use the existing single-line parser on the rest
        pred, detected = parse_response(rest)
        results[idx] = (pred, detected)

    # Build ordered list; fill any missing indices with default
    ordered = []
    for i in range(1, expected_count + 1):
        ordered.append(results.get(i, (0, "")))
    return ordered


# =====================================================
# Process a BATCH of sentences (called per thread)
# =====================================================
def process_batch(batch):
    """
    batch: list of (sent_id, tokens, vid)
    Returns list of (gold, pred, sent_id, label, detected).
    """
    indexed_sentences = []
    golds = []
    sent_ids = []
    for local_idx, (sent_id, tokens, vid) in enumerate(batch, start=1):
        text = " ".join(tokens)
        indexed_sentences.append((local_idx, text))
        golds.append(int(has_mwe(vid)))
        sent_ids.append(sent_id)

    predictions = classify_batch(indexed_sentences)

    results = []
    for i, (pred, detected) in enumerate(predictions):
        label = "MWE" if pred else "NON-MWE"
        results.append((golds[i], pred, sent_ids[i], label, detected))
    return results


# =====================================================
# Multithread + batched prediction
# =====================================================
def predict_multithread(subset):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Split dataset into batches of BATCH_SIZE
    batches = [
        subset[i : i + BATCH_SIZE]
        for i in range(0, len(subset), BATCH_SIZE)
    ]
    total_batches = len(batches)
    print(f"  Batches: {total_batches}  (BATCH_SIZE={BATCH_SIZE}, "
          f"~{total_batches * 1} API calls with {MAX_CONCURRENT} threads)")

    y_true = []
    y_pred = []
    rows = []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {
            executor.submit(process_batch, b): i
            for i, b in enumerate(batches)
        }

        for future in tqdm(as_completed(futures), total=total_batches,
                           desc="GPT-5.2 inference (batched)"):
            batch_results = future.result()
            for gold, pred, sent_id, label, detected in batch_results:
                y_true.append(gold)
                y_pred.append(pred)
                rows.append((sent_id, label, detected))

    # Write all results at once
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("id_sentence,label,detected_mwe\n")
        for sent_id, label, detected in rows:
            detected_safe = detected.replace(",", " ")
            f.write(f"{sent_id},{label},{detected_safe}\n")

    return y_true, y_pred


# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    print("Loading evaluation subset …")
    evaluation_subset = load_subset(SUBSET_FILE)
    print(f"Subset size: {len(evaluation_subset)}")
    print(f"Gold MWE: {sum(int(has_mwe(v)) for _, _, v in evaluation_subset)}")
    print(f"Concurrent workers: {MAX_CONCURRENT}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated API calls: ~{len(evaluation_subset) // BATCH_SIZE + 1}")
    print()

    t0 = time.time()
    y_true, y_pred = predict_multithread(evaluation_subset)
    elapsed = time.time() - t0

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    print(f"\n========== Results GPT-5.2 ==========")
    print(f"Deployment        : {DEPLOYMENT_NAME}")
    print(f"Time              : {elapsed:.1f}s ({len(evaluation_subset)/elapsed:.1f} sent/s)")
    print(f"Accuracy          : {acc:.4f}")
    print(f"F1                : {f1:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print(f"\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["NON-MWE", "MWE"]))



# ========== Results GPT-5.2 ==========
# Deployment        : gpt-5.2
# Time              : 558.5s (68.2 sent/s)
# Accuracy          : 0.9170
# F1                : 0.6637
# Precision         : 0.5487
# Recall            : 0.8397

# Detailed report:
#               precision    recall  f1-score   support

#      NON-MWE       0.98      0.93      0.95     34358
#          MWE       0.55      0.84      0.66      3711

#     accuracy                           0.92     38069
#    macro avg       0.77      0.88      0.81     38069
# weighted avg       0.94      0.92      0.92     38069