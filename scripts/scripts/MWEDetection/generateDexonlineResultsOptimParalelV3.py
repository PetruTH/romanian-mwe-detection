# =====================================================
# V3 — Improved MWE Detection via DexOnline
#
# Changes vs V2:
# 1. Diacritics normalization (ş→ș, ţ→ț)
# 2. Lemma-aware candidate generation (verb lemma always included)
# 3. Reflexive clitic handling (se/și for IRV detection)
# 4. Smarter DexOnline matching (partial match scoring + threshold)
# 5. Adverb/adjective children as MWE components (not just NOUN obj)
# =====================================================

import spacy
import json
import re
import time
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from concurrent.futures import ThreadPoolExecutor, as_completed
import tqdm

# =====================================================
# Config
# =====================================================
DEXONLINE_FILE = "Definition.json"
SUBSET_FILE = "test.cupt"
OUTPUT_FILE = "predictions_v3_final.csv"
N_WORKERS = 6

# Minimum ratio of candidate words found in a DexOnline entry
# to count as a match. 1.0 = all words must match (same as V2).
# Lowering this allows partial matches for discontinuous MWEs.
MATCH_THRESHOLD = 0.75

# =====================================================
# Load SpaCy
# =====================================================
nlp = spacy.load("ro_core_news_lg")

# =====================================================
# IMPROVEMENT 1 — Robust text normalization
# =====================================================
_DIACRITICS = str.maketrans({
    'ş': 'ș', 'Ş': 'Ș',
    'ţ': 'ț', 'Ţ': 'Ț',
    'ã': 'ă', 'Ã': 'Ă',
})

def normalize_text(text: str) -> str:
    """Lowercase + fix old-style diacritics + collapse whitespace."""
    text = text.lower()
    text = text.translate(_DIACRITICS)
    text = text.replace('\xa0', ' ')          # &nbsp;
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================
# Load Dexonline JSON + build inverted index
# =====================================================
print("Loading Dexonline JSON \u2026")
t0 = time.time()

dexonline_entries: list[str] = []

with open(DEXONLINE_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)
    for entry in data["Definition"]:
        internal = entry.get("internalRep", "")
        internal = normalize_text(internal)
        if internal:
            dexonline_entries.append(internal)

print(f"Dexonline entries loaded: {len(dexonline_entries)}")

# ── Build inverted index: word → set of entry indices ──
# For each entry, extract all "words" (tokens split on whitespace)
# and map each word to the indices of entries that contain it.
# At query time we intersect sets instead of scanning 1.2M entries.
print("Building inverted index \u2026")

# Minimum word length to index (skip 1-char tokens which match everywhere)
_MIN_INDEX_LEN = 2

inverted_index: dict[str, set[int]] = defaultdict(set)

for idx, entry_text in enumerate(dexonline_entries):
    # Tokenize on whitespace + common punctuation
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/]+', entry_text)
    for w in words:
        if len(w) >= _MIN_INDEX_LEN:
            inverted_index[w].add(idx)

print(f"Inverted index built in {time.time() - t0:.1f}s  "
      f"({len(inverted_index)} unique tokens)")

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

print("Loading evaluation subset …")
evaluation_subset = load_subset(SUBSET_FILE)
print(f"Subset size: {len(evaluation_subset)}")

# =====================================================
# Gold label
# =====================================================
def has_mwe(vid_list):
    for v in vid_list:
        if v not in ("_", "*") and any(ch.isdigit() for ch in v):
            return True
    return False

# =====================================================
# IMPROVEMENT 2+3+5 — Better candidate detection
# =====================================================
# Dependency relations that signal MWE arguments
_OBJ_DEPS  = {'obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', 'fixed', 'nmod',
              'advmod'}  # IMPROVEMENT: advmod captures "a da afară", "a trece bine"
# POS tags that can be MWE arguments
_OBJ_POS   = {'NOUN', 'PROPN', 'PRON', 'ADJ', 'ADV', 'ADP'}
# Auxiliary dependency labels to skip in surface form
_AUX_DEPS  = {'aux', 'aux:pass', 'cop', 'auxpass'}

# Maximum number of content words in a valid MWE candidate.
# Real VMWEs have avg length 2.15 words (Barbu Mititelu et al., 2019).
# Anything above 6 content words is almost certainly not an MWE.
_MAX_MWE_CONTENT_WORDS = 6


def _has_definite_det(token) -> bool:
    """
    Check if a noun has a definite determiner child.
    
    In Romanian, definite articles are suffixed ("casa" vs "o casă"),
    but spaCy may parse a separate DET child for demonstratives etc.
    We also check the morphological features for Definite=Def.
    
    Heuristic: if the noun's direct object in a verb+noun pair has
    Definite=Def AND no fixed/compound children, it's more likely
    a literal usage ("cumpără pâinea") than an MWE ("ia parte").
    """
    # Check morph features
    morph = token.morph
    if 'Definite=Def' in str(morph):
        # Exception: some MWEs use definite nouns ("fura somnul", "vedea lumina zilei")
        # Don't reject if the noun has fixed/compound children (likely MWE)
        has_fixed = any(c.dep_ in ('fixed', 'compound') for c in token.children)
        if not has_fixed:
            return True
    return False


def _is_copulative_verb(token) -> bool:
    """Check if token is a copulative verb (fi, deveni, rămâne, etc.)."""
    return (token.lemma_.lower() in ('fi', 'deveni', 'rămâne', 'părea', 'ajunge')
            or token.dep_ == 'cop')


def _collect_reflexive(verb, doc) -> list:
    """
    IMPROVEMENT 3: Detect reflexive clitics (se/și) attached to a verb.
    These are critical for IRV identification ('a se face', 'a se gândi').
    """
    reflexives = []
    for child in verb.children:
        if child.dep_ in ('expl:pv', 'expl:pass', 'expl', 'expl:impers'):
            reflexives.append(child)
        elif child.text.lower() in ('se', 'și', 's-', '-se', '-și') and child.dep_ != 'punct':
            reflexives.append(child)
    return reflexives


def _collect_fixed(token, doc) -> list:
    """Collect tokens linked by the 'fixed' relation (e.g. 'în vedere')."""
    fixed_tokens = []
    for child in token.children:
        if child.dep_ == 'fixed':
            fixed_tokens.append(child)
            # Recurse one level (fixed chains)
            for grandchild in child.children:
                if grandchild.dep_ == 'fixed':
                    fixed_tokens.append(grandchild)
    return fixed_tokens


# POS tags / dep labels for tokens to EXCLUDE from the readable phrase
# (subject pronouns, auxiliaries, determiners that leak into the span)
_SKIP_DEPS = _AUX_DEPS | {'nsubj', 'nsubj:pass'}
_SKIP_POS_IN_PHRASE = {'DET'}
# Personal pronouns that are NOT reflexive clitics
_SUBJECT_PRONOUNS = {'eu', 'tu', 'el', 'ea', 'noi', 'voi', 'ei', 'ele',
                      'sine', 'dumneavoastră', 'mine', 'tine'}

# Short function words that match as substrings in almost any DexOnline entry.
# Exclude them from the lookup set (but keep them in the displayed phrase).
_STOPWORDS_FOR_LOOKUP = {
    'a', 'al', 'ale', 'ai', 'o', 'un', 'una', 'unor',
    'de', 'la', 'în', 'pe', 'cu', 'din', 'prin', 'sub',
    'și', 'sau', 'ca', 'că', 'ce', 'cum', 'nu', 'ne',
    'mai', 'tot', 'fi', 'e', 'este', 'sunt', 'era', 'fost',
    'i', 'l', 'le', 'li', 'mi', 'ni', 'vi', 'i-', 'l-',
    's-', '-i', '-l', '-o', 'c', 'u',
}


def _build_phrase_and_lookup(tokens_in_span, verb, reflexives, doc):
    """
    From the tokens in a candidate span, build:
      - phrase: the actual text in sentence order (for display)
      - lookup_words: set of lemmas + surface forms (for DexOnline search)

    Filters out subject pronouns, auxiliaries and determiners so the
    displayed phrase is clean.
    """
    # Sort tokens by position in sentence
    ordered = sorted(tokens_in_span, key=lambda t: t.i)
    refl_indices = {t.i for t in reflexives}

    phrase_parts = []
    lookup_words = set()

    for tok in ordered:
        if tok.is_punct or not tok.text.strip():
            continue

        # Skip auxiliaries
        if tok.dep_ in _AUX_DEPS:
            continue

        # Skip subject pronouns (not reflexive clitics)
        if (tok.dep_ in ('nsubj', 'nsubj:pass')
                and tok.i not in refl_indices
                and tok.text.lower() not in ('se', 'și', 's-', '-se', '-și')):
            continue

        # Skip personal pronouns that are clearly subjects
        if tok.text.lower() in _SUBJECT_PRONOUNS and tok.i not in refl_indices:
            continue

        # Skip determiners unless they are part of a fixed expression
        if tok.pos_ in _SKIP_POS_IN_PHRASE and tok.dep_ != 'fixed':
            continue

        phrase_parts.append(tok.text)

        lemma_n = normalize_text(tok.lemma_)
        form_n  = normalize_text(tok.text)

        # Only add to lookup if not a stopword (too short / too common)
        if lemma_n not in _STOPWORDS_FOR_LOOKUP:
            lookup_words.add(lemma_n)
        if form_n not in _STOPWORDS_FOR_LOOKUP:
            lookup_words.add(form_n)

    # Always include verb lemma (infinitive) for DexOnline lookup
    verb_lemma = normalize_text(verb.lemma_)
    if verb_lemma not in _STOPWORDS_FOR_LOOKUP:
        lookup_words.add(verb_lemma)

    phrase = ' '.join(phrase_parts)
    return phrase, lookup_words


def detect_verbal_mwe(doc):
    """
    Detect verbal MWE candidates from a parsed sentence.

    Returns a list of (phrase, lookup_words) tuples where:
      - phrase: the actual words in sentence order (readable)
      - lookup_words: set of lemmas + forms for DexOnline matching

    Morphological/syntactic rules:
      R1. advmod children included ("a da afară")
      R2. Copulative verbs: nsubj is also a candidate ("fi vorba", "fura somnul")
      R3. Reject candidates with only 1 lookup word after stopword filtering
      R4. Reject candidates with too many content words (> 6)
      R5. Penalize candidates where the noun has Definite=Def (literal heuristic)
    """
    candidates = []
    seen_spans = set()

    for token in doc:
        if token.pos_ not in ('VERB', 'AUX'):
            continue

        verb = token

        auxs = sorted(
            {t for t in list(verb.lefts) + list(verb.rights)
             if t.dep_ in _AUX_DEPS},
            key=lambda t: t.i,
        )

        reflexives = _collect_reflexive(verb, doc)

        # ── R2: For copulative verbs, also consider nsubj as MWE part ──
        # "fi vorba", "fura somnul" — the subject IS part of the MWE
        child_deps_to_check = _OBJ_DEPS
        if _is_copulative_verb(verb):
            child_deps_to_check = child_deps_to_check | {'nsubj', 'nsubj:pass'}

        for child in verb.children:
            if child.dep_ not in child_deps_to_check:
                continue
            if child.pos_ not in _OBJ_POS:
                continue

            # ── R5: Skip if noun has definite article (literal usage) ──
            # "cumpără pâinea" is literal, "ia parte" is MWE
            if (child.pos_ in ('NOUN', 'PROPN')
                    and child.dep_ in ('obj', 'dobj', 'iobj')
                    and _has_definite_det(child)):
                continue

            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue

            fixed_extras = _collect_fixed(child, doc)
            obj_indices.extend(t.i for t in fixed_extras)

            refl_indices = [t.i for t in reflexives]

            indices = (
                [verb.i]
                + [t.i for t in auxs]
                + refl_indices
                + obj_indices
            )
            span_start = min(indices)
            span_end   = max(indices) + 1

            key = (span_start, span_end)
            if key in seen_spans:
                continue
            seen_spans.add(key)

            span_tokens = [doc[i] for i in range(span_start, span_end)]
            phrase, lookup_words = _build_phrase_and_lookup(
                span_tokens, verb, reflexives, doc
            )

            # ── R3: Require at least 2 lookup words ──
            if len(lookup_words) < 2:
                continue

            # ── R4: Reject overly long candidates ──
            content_count = sum(1 for p in phrase.split() if p.lower() not in _STOPWORDS_FOR_LOOKUP)
            if content_count > _MAX_MWE_CONTENT_WORDS:
                continue

            if lookup_words and phrase:
                candidates.append((phrase, lookup_words))

        # Also emit verb+reflexive-only candidate for bare IRVs
        if reflexives:
            irv_tokens = [verb] + reflexives
            phrase, lookup_words = _build_phrase_and_lookup(
                irv_tokens, verb, reflexives, doc
            )
            key_irv = (verb.i, verb.i + 1, 'irv')
            if key_irv not in seen_spans and phrase:
                seen_spans.add(key_irv)
                candidates.append((phrase, lookup_words))

    return candidates

# =====================================================
# IMPROVEMENT 4 — Inverted index matching
# =====================================================
def is_mwe_in_dexonline(candidates):
    """
    For each candidate (phrase, lookup_words), use the inverted index
    to find DexOnline entries that contain the candidate words.

    Returns (found: bool, phrase: str).
    """
    best_score = 0.0
    best_phrase = ""

    for phrase, lookup_words in candidates:
        if not lookup_words:
            continue

        n = len(lookup_words)
        required = int(n * MATCH_THRESHOLD)

        # Collect entry sets for each lookup word present in the index
        word_sets = []
        for w in lookup_words:
            if w in inverted_index:
                word_sets.append(inverted_index[w])

        if not word_sets:
            continue

        # Fast path: all words must match → intersect all sets
        if required >= n and len(word_sets) == n:
            common = word_sets[0]
            for s in word_sets[1:]:
                common = common & s
                if not common:
                    break
            if common:
                return True, phrase
            continue

        # General path: count per-entry hits
        entry_hits: dict[int, int] = {}
        for s in word_sets:
            for entry_idx in s:
                entry_hits[entry_idx] = entry_hits.get(entry_idx, 0) + 1

        if entry_hits:
            max_hits = max(entry_hits.values())
            score = max_hits / n

            if score > best_score:
                best_score = score
                best_phrase = phrase

            if score >= 1.0:
                return True, best_phrase

    if best_score >= MATCH_THRESHOLD:
        return True, best_phrase

    return False, ""

# =====================================================
# Process a single sentence (no file I/O — collect in memory)
# =====================================================
def process_sentence(data):
    sent_id, tokens, vid = data

    text = " ".join(tokens)
    # Apply same diacritics fix to input text
    text = text.translate(_DIACRITICS)
    doc = nlp(text)

    candidates = detect_verbal_mwe(doc)
    pred, detected = is_mwe_in_dexonline(candidates)
    pred = int(pred)

    gold = int(has_mwe(vid))
    label = "MWE" if pred else "NON-MWE"

    return gold, pred, sent_id, label, detected

# =====================================================
# Multithread prediction
# =====================================================
def predict_multithread(subset):
    y_true = []
    y_pred = []
    rows = []

    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = [executor.submit(process_sentence, s) for s in subset]

        for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
            gold, pred, sent_id, label, detected = future.result()
            y_true.append(gold)
            y_pred.append(pred)
            rows.append((sent_id, label, detected))

    # Write all results at once — no per-thread file contention
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("id_sentence,label,detected_mwe\n")
        for sent_id, label, detected in rows:
            f.write(f"{sent_id},{label},{detected}\n")

    return y_true, y_pred

# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    y_true, y_pred = predict_multithread(evaluation_subset)

    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)

    print("\n========== Results V3 ==========")
    print(f"Match threshold : {MATCH_THRESHOLD}")
    print(f"Accuracy        : {acc:.4f}")
    print(f"F1              : {f1:.4f}")
    print(f"Precision       : {prec:.4f}")
    print(f"Recall          : {rec:.4f}")
    print("\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["NON-MWE", "MWE"]))








# ========== Results V3 ==========
# Match threshold : 0.75
# Accuracy        : 0.8853
# F1              : 0.5335
# Precision       : 0.4421
# Recall          : 0.6726

# Detailed report:
#               precision    recall  f1-score   support

#      NON-MWE       0.96      0.91      0.93     34358
#          MWE       0.44      0.67      0.53      3711

#     accuracy                           0.89     38069
#    macro avg       0.70      0.79      0.73     38069
# weighted avg       0.91      0.89      0.90     38069








