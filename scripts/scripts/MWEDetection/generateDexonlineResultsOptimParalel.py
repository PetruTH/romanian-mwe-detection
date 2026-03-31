import spacy
import json
import threading
from sklearn.metrics import accuracy_score, f1_score
from concurrent.futures import ThreadPoolExecutor, as_completed
import tqdm

# =====================================================
# CONFIG
# =====================================================
DEXONLINE_FILE = "Definition.json"
SUBSET_FILE = "subset_test2.cupt"
OUTPUT_FILE = "predictions_log_full.csv"
MAX_WORKERS = 8  # adjust (6–10 recommended for 16GB RAM)

# =====================================================
# Load SpaCy
# =====================================================
print("Loading SpaCy model...")
nlp = spacy.load("ro_core_news_lg")
nlp.max_length = 5_000_000

# =====================================================
# Load Dexonline (optimized representation)
# Each entry = set of words
# =====================================================
print("Loading Dexonline JSON...")

dexonline_entries = []

with open(DEXONLINE_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)
    for entry in data["Definition"]:
        text = entry.get("internalRep", "")
        words = [w.lower() for w in text.split() if w.strip()]
        if words:
            dexonline_entries.append(set(words))

print(f"Dexonline entries loaded: {len(dexonline_entries)}")

# =====================================================
# Load evaluation subset (with source_sent_id)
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
                    # format: # source_sent_id = . . corola-55541
                    sent_id = line.split()[-1]
                continue

            parts = line.split("\t")
            tokens.append(parts[1])
            vids.append(parts[-1])

    if tokens:
        sentences.append((sent_id, tokens, vids))

    return sentences


print("Loading evaluation subset...")
evaluation_subset = load_subset(SUBSET_FILE)
print(f"Evaluation subset size: {len(evaluation_subset)}")

# =====================================================
# Gold label
# =====================================================
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*"):
            if any(ch.isdigit() for ch in v):
                return True
    return False

# =====================================================
# Verbal MWE detection (your rules preserved)
# =====================================================
def detect_verbal_mwe(doc):
    candidates = []
    seen_spans = set()

    for token in doc:
        if token.pos_ != 'VERB' and token.dep_ != 'ROOT':
            continue

        verb = token

        auxs = [t for t in list(verb.lefts) + list(verb.rights)
                if t.dep_ in ('aux', 'aux:pass', 'cop', 'auxpass')]
        auxs = sorted(set(auxs), key=lambda t: t.i)

        for child in verb.children:
            if child.dep_ not in ('obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', "fixed"):
                continue
            if child.pos_ not in ('NOUN', 'PROPN', 'PRON'):
                continue

            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue

            indices = [verb.i] + [t.i for t in auxs] + obj_indices
            span_start = min(indices)
            span_end = max(indices) + 1

            span_key = (span_start, span_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            span = doc[span_start:span_end]
            candidates.append(span.text)

    return candidates

# =====================================================
# Dexonline match:
# All words of candidate must be in the SAME entry
# =====================================================
def is_mwe_in_dexonline(candidate):
    words = [w.lower() for w in candidate.split() if w.strip()]
    if not words:
        return False

    for entry_set in dexonline_entries:
        if all(word in entry_set for word in words):
            return True

    return False

# =====================================================
# Thread-safe logging
# =====================================================
write_lock = threading.Lock()

# Write header once
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("id_sentence,label,detected_mwe\n")

# =====================================================
# Process one sentence
# =====================================================
def process_sentence(sentence_data):
    sent_id, tokens, vid = sentence_data

    doc = nlp(" ".join(tokens))
    candidates = detect_verbal_mwe(doc)

    pred = 0
    detected_candidate = ""

    for c in candidates:
        if is_mwe_in_dexonline(c):
            pred = 1
            detected_candidate = c
            break

    gold = int(has_mwe(vid))
    label_str = "MWE" if pred == 1 else "NON-MWE"

    # incremental write (safe)
    with write_lock:
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"{sent_id},{label_str},{detected_candidate}\n")
            f.flush()

    return gold, pred

# =====================================================
# Multithread prediction
# =====================================================
def predict_mwe_multithread(subset, max_workers=8):
    y_true = []
    y_pred = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_sentence, s) for s in subset]

        for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
            gold, pred = future.result()
            y_true.append(gold)
            y_pred.append(pred)

    return y_true, y_pred

# =====================================================
# Run
# =====================================================
print("Starting prediction...")
y_true, y_pred = predict_mwe_multithread(evaluation_subset, MAX_WORKERS)

# =====================================================
# Evaluation
# =====================================================
acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\nResults (SpaCy + Dexonline)")
print(f"Accuracy: {acc:.4f}")
print(f"F1 score: {f1:.4f}")
print(f"Predictions saved to: {OUTPUT_FILE}")


# whole dataset results
# Results (SpaCy + Dexonline)
# Accuracy: 0.9098
# F1 score: 0.3215