import spacy
import json
from sklearn.metrics import accuracy_score, f1_score
import tqdm

# -----------------------------
# Load SpaCy model
# -----------------------------
nlp = spacy.load("ro_core_news_lg")

# -----------------------------
# Load Dexonline JSON efficiently
# -----------------------------
DEXONLINE_FILE = "Definition.json"

print("Streaming Dexonline JSON...")

dexonline_entries = []
with open(DEXONLINE_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)
    for entry in data["Definition"]:
        text = entry.get("internalRep", "")
        # store each entry as a set of lowercase words for fast lookup
        words_set = set(w.lower() for w in text.split())
        dexonline_entries.append(words_set)

print(f"Dexonline entries loaded: {len(dexonline_entries)}")

# -----------------------------
# Load evaluation subset
# -----------------------------
SUBSET_FILE = "subset_test2.cupt"

def load_subset(filepath):
    sentences = []
    tokens = []
    vids = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append((tokens, vids))
                    tokens, vids = [], []
                continue
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            tokens.append(parts[1])
            vids.append(parts[-1])
    if tokens:
        sentences.append((tokens, vids))
    return sentences

evaluation_subset = load_subset(SUBSET_FILE)
print(f"Evaluation subset size: {len(evaluation_subset)}")

# -----------------------------
# MWE detection heuristics
# -----------------------------
def detect_verbal_mwe(doc):
    candidates = []
    seen_spans = set()
    for token in doc:
        if token.pos_ != 'VERB' and token.dep_ != 'ROOT':
            continue
        verb = token
        auxs = [t for t in list(verb.lefts) + list(verb.rights) if t.dep_ in ('aux', 'aux:pass', 'cop', 'auxpass')]
        auxs = sorted(set(auxs), key=lambda t: t.i)
        for child in verb.children:
            if child.dep_ not in ('obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', "fixed"):
                continue
            if child.pos_ not in ('NOUN', 'PROPN', 'PRON'):
                continue
            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue
            indices_for_span = [verb.i] + [t.i for t in auxs] + obj_indices
            span_start = min(indices_for_span)
            span_end = max(indices_for_span) + 1
            span_key = (span_start, span_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)
            span = doc[span_start:span_end]
            # candidate = text of span
            candidates.append(span.text)
    return candidates

# -----------------------------
# Check candidate in Dexonline entry
# -----------------------------
def is_mwe_in_dexonline(candidate, dexonline_entries):
    words = [w.lower() for w in candidate.split() if w.strip()]
    for entry_set in dexonline_entries:
        if all(word in entry_set for word in words):
            return True
    return False

# -----------------------------
# Detect & predict
# -----------------------------
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*"):
            if any(ch.isdigit() for ch in v):
                return True
    return False

def predict_mwe(subset, dexonline_entries):
    y_true = []
    y_pred = []

    for tokens, vid in tqdm.tqdm(subset):
        doc = nlp(" ".join(tokens))
        candidates = detect_verbal_mwe(doc)
        pred = int(any(is_mwe_in_dexonline(c, dexonline_entries) for c in candidates))
        gold = int(has_mwe(vid))
        y_true.append(gold)
        y_pred.append(pred)

    return y_true, y_pred

# -----------------------------
# Evaluate
# -----------------------------
y_true, y_pred = predict_mwe(evaluation_subset, dexonline_entries)

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\nResults (SpaCy + Dexonline JSON)")
print(f"Accuracy: {acc:.4f}")
print(f"F1 score: {f1:.4f}")