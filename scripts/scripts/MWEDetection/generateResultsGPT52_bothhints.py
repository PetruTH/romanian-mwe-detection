# =====================================================
# GPT-5.2 + Both Hints — MWE Detection
#
# Uses GPT-5.2 with BOTH DexOnline V4 and RoBERT
# predictions as hints in the user prompt.
# The LLM sees both systems' predictions and can
# adjudicate between them.
# =====================================================

import csv
import json
import re
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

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
DEXONLINE_PRED_FILE = "predictions_v4_final.csv"
ROBERT_PRED_FILE = "predictions_robert_sentence.csv"
OUTPUT_FILE = "predictions_gpt52_bothhints.csv"

MAX_CONCURRENT = 10
BATCH_SIZE = 10
MAX_RETRIES = 3
RETRY_DELAY = 2
TEMPERATURE = 0.0

# =====================================================
# Azure OpenAI client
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

# =====================================================
# System prompt — batched dual-hint adjudicator
# =====================================================
SYSTEM_PROMPT = """\
You are an expert linguist specializing in Romanian verbal multiword expressions (MWEs).

You will receive MULTIPLE Romanian sentences, each on its own line prefixed with its index (e.g. "[1] …").
Each sentence is followed by hints from TWO automated systems.
For EACH sentence, determine whether it contains at least one **verbal MWE**.

You receive hints from:
1. **DexOnline** (rule-based dictionary lookup): ~71% F1, good recall but flags some literal/passive uses as MWE.
2. **RoBERT** (fine-tuned neural model): ~94% F1, very accurate but can occasionally miss or hallucinate MWEs.

When both systems agree → strong signal, you should usually follow.
When they disagree → apply your own linguistic expertise to break the tie.
When both say NON-MWE → very likely correct, only override if you see a clear MWE.

Verbal MWE categories (PARSEME Shared Task):
- **VID** (Verbal Idiom): verb + complement with non-compositional meaning. E.g. "a avea loc", "a lua parte".
- **IRV** (Inherently Reflexive Verb): a verb that either (a) CANNOT be used without the reflexive clitic se/și, OR (b) has a DIFFERENT meaning without the clitic. This is an MWE. E.g. "a se gândi" (cannot drop "se"), "a se naște", "a se ridica" ("a ridica" = to lift, "a se ridica" = to rise — meaning changes), "a se întoarce" ("a întoarce" = to turn sth, "a se întoarce" = to return).
- **LVC.full** (Light Verb Construction): light verb + predicative noun. E.g. "a lua o decizie".
- **LVC.cause** (Light Verb Construction — causative): E.g. "a pune în vânzare".

CRITICAL — IRV vs. Passive Reflexive:
- **IRV = MWE**: if removing "se" makes the verb ungrammatical OR changes the meaning, it IS an IRV (MWE). Examples: "a se ridica" (to rise), "a se gândi" (to think), "a se naște" (to be born), "a se afla" (to be located), "a se teme" (to fear), "a se întoarce" (to return).
- **Passive reflexive = NOT MWE**: "se" is only used to form passive voice — the verb keeps its active meaning but the subject becomes the patient. Examples: "se construiește un pod", "se organizează cursuri", "se execută lucrări".
- When in doubt, ask: does the verb exist without "se" with the SAME meaning? If NO → IRV (MWE). If YES and "se" merely makes it passive → NOT MWE.

Other distinctions:
- Literal verb+object is NOT an MWE.
- Only VERBAL MWEs count.

For EACH sentence output EXACTLY one line in this format:
[index] LABEL: MWE | DETECTED: <the MWE text>
or
[index] LABEL: NON-MWE

You MUST output exactly one line per input sentence, in the same order.

Example input:
[1] Sentence: Aici a avut loc o bătaie ca-n filme.
    DexOnline hint: MWE detected — "a avut loc"
    RoBERT hint: MWE detected — "a avut loc"
    Agreement: Both systems agree: MWE.
[2] Sentence: Informații se pot obține la telefon.
    DexOnline hint: NON-MWE
    RoBERT hint: NON-MWE
    Agreement: Both systems agree: NON-MWE.
[3] Sentence: El s-a gândit mult la problema asta.
    DexOnline hint: NON-MWE
    RoBERT hint: MWE detected — "s-a gândit"
    Agreement: Systems DISAGREE — use your own judgment.

Example output:
[1] LABEL: MWE | DETECTED: a avut loc
[2] LABEL: NON-MWE
[3] LABEL: MWE | DETECTED: s-a gândit
"""

# =====================================================
# Load helpers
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


def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*") and any(ch.isdigit() for ch in v):
            return True
    return False


def load_dexonline_predictions(filepath):
    preds = {}
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            preds[row["id_sentence"]] = {
                "label": row["label"],
                "detected": row.get("detected_mwe", ""),
            }
    return preds


def load_robert_predictions(filepath):
    preds = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            preds.append({
                "label": row["label"],
                "detected": row.get("detected_mwe", ""),
            })
    return preds


def parse_response(text: str) -> tuple[int, str]:
    text = text.strip()
    if "LABEL:" in text.upper():
        after_label = text.split(":", 1)[1].strip() if ":" in text else text
    else:
        after_label = text
    upper = after_label.upper()
    if "NON-MWE" in upper or "NON_MWE" in upper or "NONMWE" in upper:
        return 0, ""
    if "MWE" in upper:
        detected = ""
        if "|" in after_label:
            parts = after_label.split("|", 1)
            detected_part = parts[1].strip()
            if ":" in detected_part:
                detected = detected_part.split(":", 1)[1].strip()
            else:
                detected = detected_part
        return 1, detected
    lower = text.lower()
    if any(kw in lower for kw in ["is an mwe", "contains a", "verbal idiom",
                                    "inherently reflexive", "light verb"]):
        return 1, ""
    return 0, ""


# =====================================================
# Call Azure OpenAI for a BATCH of sentences with both hints
# =====================================================
def classify_batch(indexed_entries: list[tuple[int, str, dict, dict]]) -> list[tuple[int, str]]:
    """
    Send a batch of (local_index, sentence_text, dex_hint, robert_hint) to GPT.
    Returns list of (pred, detected_mwe) in the SAME order.
    """
    user_lines = []
    for idx, text, dex_hint, robert_hint in indexed_entries:
        # Build DexOnline hint text
        dex_label = dex_hint.get("label", "NON-MWE")
        dex_detected = dex_hint.get("detected", "")
        if dex_label == "MWE" and dex_detected:
            dex_text = f'MWE detected — "{dex_detected}"'
        elif dex_label == "MWE":
            dex_text = "MWE detected (no specific span)"
        else:
            dex_text = "NON-MWE"

        # Build RoBERT hint text
        rob_label = robert_hint.get("label", "NON-MWE")
        rob_detected = robert_hint.get("detected", "")
        if rob_label == "MWE" and rob_detected:
            rob_text = f'MWE detected — "{rob_detected}"'
        elif rob_label == "MWE":
            rob_text = "MWE detected (no specific span)"
        else:
            rob_text = "NON-MWE"

        # Agreement status
        if dex_label == rob_label:
            agreement = f"Both systems {'agree: MWE' if dex_label == 'MWE' else 'agree: NON-MWE'}."
        else:
            agreement = "Systems DISAGREE — use your own judgment."

        user_lines.append(f"[{idx}] Sentence: {text}")
        user_lines.append(f"    DexOnline hint: {dex_text}")
        user_lines.append(f"    RoBERT hint: {rob_text}")
        user_lines.append(f"    Agreement: {agreement}")
    user_prompt = "\n".join(user_lines)

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=TEMPERATURE,
            )
            reply = response.choices[0].message.content
            return parse_batch_response(reply, len(indexed_entries))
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
                return [(0, "")] * len(indexed_entries)


# =====================================================
# Parse batched GPT response
# =====================================================
def parse_batch_response(text: str, expected_count: int) -> list[tuple[int, str]]:
    results = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        idx_match = re.match(r"\[(\d+)\]", line)
        if idx_match:
            idx = int(idx_match.group(1))
            rest = line[idx_match.end():].strip()
        else:
            continue
        pred, detected = parse_response(rest)
        results[idx] = (pred, detected)
    ordered = []
    for i in range(1, expected_count + 1):
        ordered.append(results.get(i, (0, "")))
    return ordered


# =====================================================
# Process a BATCH of sentences (called per thread)
# =====================================================
def process_batch(batch, dex_preds, robert_preds, batch_start_idx):
    indexed_entries = []
    golds = []
    sent_ids = []
    for local_idx, (sent_id, tokens, vid) in enumerate(batch, start=1):
        global_idx = batch_start_idx + local_idx - 1
        text = " ".join(tokens)
        dex_hint = dex_preds.get(sent_id, {"label": "NON-MWE", "detected": ""})
        robert_hint = (robert_preds[global_idx]
                       if global_idx < len(robert_preds)
                       else {"label": "NON-MWE", "detected": ""})
        indexed_entries.append((local_idx, text, dex_hint, robert_hint))
        golds.append(int(has_mwe(vid)))
        sent_ids.append(sent_id)

    predictions = classify_batch(indexed_entries)

    results = []
    for i, (pred, detected) in enumerate(predictions):
        label = "MWE" if pred else "NON-MWE"
        results.append((golds[i], pred, sent_ids[i], label, detected))
    return results


# =====================================================
# Multithread + batched prediction
# =====================================================
def predict_multithread(subset, dex_preds, robert_preds):
    batches = [
        subset[i : i + BATCH_SIZE]
        for i in range(0, len(subset), BATCH_SIZE)
    ]
    batch_start_indices = list(range(0, len(subset), BATCH_SIZE))
    total_batches = len(batches)
    print(f"  Batches: {total_batches}  (BATCH_SIZE={BATCH_SIZE}, "
          f"~{total_batches} API calls with {MAX_CONCURRENT} threads)")

    y_true, y_pred, rows = [], [], []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {
            executor.submit(process_batch, b, dex_preds, robert_preds, batch_start_indices[i]): i
            for i, b in enumerate(batches)
        }
        for future in tqdm(as_completed(futures), total=total_batches,
                           desc="GPT-5.2 + BothHints (batched)"):
            batch_results = future.result()
            for gold, pred, sent_id, label, detected in batch_results:
                y_true.append(gold)
                y_pred.append(pred)
                rows.append((sent_id, label, detected))
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("id_sentence,label,detected_mwe\n")
        for sent_id, label, detected in rows:
            f.write(f"{sent_id},{label},{detected.replace(',', ' ')}\n")
    return y_true, y_pred


# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    print("Loading evaluation subset …")
    evaluation_subset = load_subset(SUBSET_FILE)
    print(f"Subset size: {len(evaluation_subset)}")

    print("Loading DexOnline V4 predictions …")
    dex_preds = load_dexonline_predictions(DEXONLINE_PRED_FILE)
    print(f"DexOnline predictions loaded: {len(dex_preds)}")

    print("Loading RoBERT predictions …")
    robert_preds = load_robert_predictions(ROBERT_PRED_FILE)
    print(f"RoBERT predictions loaded: {len(robert_preds)}")
    print(f"Concurrent workers: {MAX_CONCURRENT}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Estimated API calls: ~{len(evaluation_subset) // BATCH_SIZE + 1}")
    print()

    t0 = time.time()
    y_true, y_pred = predict_multithread(evaluation_subset, dex_preds, robert_preds)
    elapsed = time.time() - t0

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    print(f"\n========== Results GPT-5.2 + Both Hints ==========")
    print(f"Time              : {elapsed:.1f}s ({len(evaluation_subset)/elapsed:.1f} sent/s)")
    print(f"Accuracy          : {acc:.4f}")
    print(f"F1                : {f1:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print(f"\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["NON-MWE", "MWE"]))



# ========== Results GPT-5.2 + Both Hints ==========
# Time              : 481.2s (79.1 sent/s)
# Accuracy          : 0.9786
# F1                : 0.8907
# Precision         : 0.8889
# Recall            : 0.8925

# Detailed report:
#               precision    recall  f1-score   support

#      NON-MWE       0.99      0.99      0.99     34358
#          MWE       0.89      0.89      0.89      3711

#     accuracy                           0.98     38069
#    macro avg       0.94      0.94      0.94     38069
# weighted avg       0.98      0.98      0.98     38069