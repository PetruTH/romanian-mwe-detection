import mariadb
import sys
import json

def connect_to_db():
    """
    Connects to mariaDB database of dexonline
    """
    try:
        conn = mariadb.connect(
            user="root",
            password="admin",
            host="127.0.0.1",
            port=3306,
            database="dexonline",
        )

    except mariadb.Error as e:
        print(f"Error connecting to MariaDB Platform: {e}")
        sys.exit(1)
    return conn

cursor = connect_to_db().cursor()

import spacy
nlp = spacy.load("ro_core_news_sm")

def detect_verbal_mwe(doc, allow_det=False, debug=False):
    """
    Detect simple verbal MWEs using dependency relations.

    Heuristics:
    - Find VERB tokens with an object-like child (dep in obj/obl/iobj/...).
    - Include auxiliaries (aux, aux:pass, cop) attached to the verb.
    - Expand the object to its full subtree (to capture compounds/conjunctions).
    - Include case/adposition tokens attached to the object (dep 'case'/'mark').
    - Skip candidates where the object has a determiner unless allow_det=True.
    - Return a list of candidate dicts with token indices and useful metadata, including 'lemmas'.
    """
    candidates = []
    seen_spans = set()

    for token in doc:
        if debug:
            print(f"Examining token: {token.text} (pos={token.pos_}, dep={token.dep_})")
        if token.pos_ != 'VERB' and token.dep_ != 'ROOT':
            continue
        verb = token

        # collect auxiliaries/copula around the verb (sorted by index)
        auxs = [t for t in list(verb.lefts) + list(verb.rights) if t.dep_ in ('aux', 'aux:pass', 'cop', 'auxpass')]
        auxs = sorted(set(auxs), key=lambda t: t.i)

        if debug:
            print(f"Found verb: {verb.text} with auxiliaries: {[t.text for t in auxs]}")

        for child in verb.children:
            if debug:
                print(f"  Checking child: {child.text} (pos={child.pos_}, dep={child.dep_})")
            if child.dep_ not in ('obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', "fixed"):
                continue
            if child.pos_ not in ('NOUN', 'PROPN', 'PRON'):
                continue

            # optionally skip objects with determiners (heuristic)
            if not allow_det:
                has_det = any(c.dep_ == 'det' for c in child.children)
                if has_det:
                    continue

            # object's full subtree
            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue

            case_tokens = [t for t in child.children if t.dep_ in ('case', 'mark') or t.pos_ == 'ADP']
            case_indices = [t.i for t in case_tokens]

            # compute final span
            indices_for_start = [verb.i] + [t.i for t in auxs] + obj_indices + case_indices
            span_start = min(indices_for_start)
            span_end = max(indices_for_start) + 1

            # avoid overlapping duplicates
            span_key = (span_start, span_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            span = doc[span_start:span_end]
            positions = list(range(span_start, span_end))

            # build ordered lemma list from the span, excluding punctuation and auxiliaries
            aux_deps = ('aux', 'aux:pass', 'cop', 'auxpass')
        
            lemmas = [
                tok.lemma_.lower()
                for tok in span
                if not tok.is_punct
                and tok.text.strip()
                and tok.dep_ not in aux_deps
            ]
            lemma_str = ' '.join(lemmas)

            original_form = [token for token in span if token.dep_ not in aux_deps and not token.is_punct and token.text.strip()]

            candidate = {
                'text': span.text,
                'original_form': original_form,
                'start': span_start,
                'end': span_end,
                'positions': positions,
                'lemmas': lemmas,
                'lemma': lemma_str,
                'verb': verb.text,
                'auxiliaries': [t.text for t in auxs],
                'noun': child.text,
                'object_subtree': ' '.join(t.text for t in sorted(child.subtree, key=lambda x: x.i))
            }
            candidates.append(candidate)
            if debug:
                print(f"Detected candidate: {candidate}")
    return candidates

def meaning_rows_for_lemmas(lemmas, original_form, cur):
    """
    For each word position build:
        (lemma OR original_form)
    Then combine all with AND.

    Example:
        (da OR dat) AND (ort OR ortul) AND (popii)
    """

    # print(f"Querying DB for lemmas: {lemmas} (original form: '{original_form}')")

    if not lemmas:
        return []

    where_clauses = []

    # --- normalize lists ---
    lemmas = [l.lower() for l in lemmas]
    originals = [t.text.lower() for t in original_form]

    # align by position (only NOUN/VERB already filtered by you)
    word_pairs = []
    for i in range(min(len(lemmas), len(originals))):
        lemma = lemmas[i]
        original = originals[i]
        word_pairs.append((lemma, original))

    # print(f"Word pairs (lemma, original): {word_pairs}")

    position_clauses = []

    for lemma, original in word_pairs:
        variants = set()

        # lemma variants
        variants.add(f"% {lemma} %")
        variants.add(f"{lemma} %")
        variants.add(f"% {lemma}")

        # original variants (if different)
        variants.add(f"% {original} %")
        variants.add(f"{original} %")
        variants.add(f"% {original}")

        sub_clauses = [
            f"LOWER(m.internalRep) LIKE '{v}'"
            for v in variants
        ]

        position_clause = "(" + " OR\n".join(sub_clauses) + ")"
        position_clauses.append(position_clause)

    # AND between word positions
    where_clauses.append("(" + "\nAND\n".join(position_clauses) + ")")

    sql = "SELECT m.* FROM Definition m WHERE m.structured = 1 AND" + " AND ".join(where_clauses) + " LIMIT 200;"

    # print("Executing SQL:")
    # print(sql)

    cur.execute(sql)
    return cur.fetchall()


def detect_and_query(doc, cur=None, allow_det=False):
    """Run detection and attach DB matches (if cursor provided)."""
    candidates = detect_verbal_mwe(doc, allow_det=allow_det)
    # print(f"Detected {len(candidates)} candidates in sentence: '{doc.text}'")
    for c in candidates:
        if cur is None:
            c['db_rows'] = []
            continue
        try:
            c['db_rows'] = meaning_rows_for_lemmas(c.get('lemmas', []), c.get('original_form', []), cur)
            # print(f"Queried DB for lemmas {c.get('lemmas', [])}, found {len(c['db_rows'])} rows")
        except Exception:
            # print(f"Error querying DB for candidate with lemmas {c.get('lemmas', [])} and original form {c.get('original_form', [])}")
            print("Exception info:", sys.exc_info())
            c['db_rows'] = []
    return candidates


import spacy
from sklearn.metrics import f1_score, accuracy_score
import tqdm

# -----------------------------
# Load SpaCy
# -----------------------------
nlp = spacy.load("ro_core_news_lg")


# -----------------------------
# Step 1: Load STATIC subset
# -----------------------------
def load_subset(filepath):
    sentences = []
    tokens = []
    vids = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Sentence boundary
            if not line:
                if tokens:
                    sentences.append((tokens, vids))
                    tokens, vids = [], []
                continue

            # Skip comments
            if line.startswith("#"):
                continue

            parts = line.split("\t")
            tokens.append(parts[1])
            vids.append(parts[-1])

    if tokens:
        sentences.append((tokens, vids))

    return sentences


# -----------------------------
# Step 2: Detect MWE presence
# -----------------------------
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*"):
            if any(ch.isdigit() for ch in v):
                return True
    return False


# -----------------------------
# Step 3: SpaCy conversion
# -----------------------------
def tokens_to_doc(tokens):
    return nlp(" ".join(tokens))


# -----------------------------
# Step 4: Predict using your pipeline
# -----------------------------
def predict_mwe(sentences_subset, cur=None):
    y_true = []
    y_pred = []

    for tokens, vid in tqdm.tqdm(sentences_subset):
        
        doc = tokens_to_doc(tokens)

        candidates = detect_and_query(doc, cur=cur, allow_det=False)
        pred = int(any(len(c['db_rows']) > 0 for c in candidates))

        gold = int(has_mwe(vid))

        y_true.append(gold)
        y_pred.append(pred)

    return y_true, y_pred


# -----------------------------
# Step 5: Load STATIC evaluation set
# -----------------------------
SUBSET_FILE = "subset_test2.cupt"

print("Loading static evaluation subset...")
evaluation_subset = load_subset(SUBSET_FILE)

print("Evaluation subset size:", len(evaluation_subset))


# Optional: show class balance
pos = sum(1 for _, vid in evaluation_subset if has_mwe(vid))
neg = len(evaluation_subset) - pos
print("Positive (gold=1):", pos)
print("Negative (gold=0):", neg)


# -----------------------------
# Step 6: Evaluate
# -----------------------------
y_true, y_pred = predict_mwe(evaluation_subset, cur=cursor)

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\nResults (SpaCy + Dexonline)")
print(f"Accuracy: {acc:.4f}")
print(f"F1 score: {f1:.4f}")