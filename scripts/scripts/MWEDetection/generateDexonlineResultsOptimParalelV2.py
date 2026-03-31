# =====================================================
# SpaCy + Dexonline JSON
# EXACT SQL LIKE '%word%' behaviour
# =====================================================

import spacy
import json
import re
import threading
from sklearn.metrics import accuracy_score, f1_score
from concurrent.futures import ThreadPoolExecutor, as_completed
import tqdm

# =====================================================
# Config
# =====================================================
DEXONLINE_FILE = "Definition.json"
SUBSET_FILE = "subset_test2.cupt"
OUTPUT_FILE = "predictions_sql_equivalent.csv"
N_WORKERS = 6

# =====================================================
# Load SpaCy
# =====================================================
nlp = spacy.load("ro_core_news_lg")

# =====================================================
# Normalize text like SQL (lowercase only)
# IMPORTANT: we keep full string for substring search
# =====================================================
def normalize_text(text):
    return text.lower()

# =====================================================
# Load Dexonline JSON (store FULL internalRep text)
# =====================================================
print("Loading Dexonline JSON (SQL-like mode)...")

dexonline_entries = []

with open(DEXONLINE_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)
    for entry in data["Definition"]:
        internal = entry.get("internalRep", "")
        internal = normalize_text(internal)
        if internal:
            dexonline_entries.append(internal)

print("Dexonline entries loaded:", len(dexonline_entries))

# =====================================================
# Load subset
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

print("Loading evaluation subset...")
evaluation_subset = load_subset(SUBSET_FILE)
print("Subset size:", len(evaluation_subset))

# =====================================================
# Gold label
# =====================================================
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*") and any(ch.isdigit() for ch in v):
            return True
    return False

# =====================================================
# Candidate detection (same rules as before)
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
            if child.dep_ not in ('obj','obl','iobj','dobj','ccomp','xcomp',"fixed"):
                continue
            if child.pos_ not in ('NOUN','PROPN','PRON'):
                continue

            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue

            indices = [verb.i] + [t.i for t in auxs] + obj_indices
            span_start = min(indices)
            span_end = max(indices) + 1

            key = (span_start, span_end)
            if key in seen_spans:
                continue
            seen_spans.add(key)

            span = doc[span_start:span_end]

            words = []
            for tok in span:
                if tok.is_punct or not tok.text.strip():
                    continue
                if tok.dep_ in ('aux','aux:pass','cop','auxpass'):
                    continue
                words.append(tok.lemma_.lower())
                words.append(tok.text.lower())

            if words:
                candidates.append(words)

    return candidates

# =====================================================
# EXACT SQL LIKE behaviour
# Each word must be substring in SAME internalRep
# =====================================================
def is_mwe_in_dexonline(candidates):
    for words in candidates:
        for entry_text in dexonline_entries:
            ok = True
            for w in words:
                if w not in entry_text:
                    ok = False
                    break
            if ok:
                return True, " ".join(words)
    return False, ""

# =====================================================
# Thread-safe logging
# =====================================================
write_lock = threading.Lock()

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("id_sentence,label,detected_mwe\n")

# =====================================================
# Process sentence
# =====================================================
def process_sentence(data):
    sent_id, tokens, vid = data

    doc = nlp(" ".join(tokens))
    candidates = detect_verbal_mwe(doc)

    pred, detected = is_mwe_in_dexonline(candidates)
    pred = int(pred)

    gold = int(has_mwe(vid))
    label = "MWE" if pred else "NON-MWE"

    with write_lock:
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"{sent_id},{label},{detected}\n")
            f.flush()

    return gold, pred

# =====================================================
# Multithread prediction
# =====================================================
def predict_multithread(subset):
    y_true = []
    y_pred = []

    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = [executor.submit(process_sentence, s) for s in subset]

        for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
            gold, pred = future.result()
            y_true.append(gold)
            y_pred.append(pred)

    return y_true, y_pred

# =====================================================
# Run
# =====================================================
y_true, y_pred = predict_multithread(evaluation_subset)

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\nResults (100% SQL-equivalent)")
print("Accuracy:", round(acc, 4))
print("F1:", round(f1, 4))


