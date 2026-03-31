# =====================================================
# V4 — Improved MWE Detection via DexOnline
#
# Changes vs V3:
#  1. PRIMARY INDEX uses `lexicon` field (multi-word headwords)
#     instead of `internalRep` — massively reduces false positives.
#  2. SECONDARY INDEX extracts #Expr.# expressions from internalRep
#     (e.g. "A face abstracție de...") — real MWEs marked by editors.
#  3. REFLEXIVE VERB SET built from #Refl.# tags — validates IRV
#     candidates instead of matching "se + verb" against noisy text.
#  4. COMMON VID LIST — hardcoded top PARSEME VIDs that are absent
#     from lexicon (e.g. "a avea loc", "a lua parte").
#  5. STRICTER threshold logic: math.ceil instead of int, minimum 2.
#  6. Better candidate extraction: also collects obl/nmod children
#     beyond immediate subtree for discontinuous MWEs.
#  7. Bare reflexive candidates now REQUIRE the verb to be in the
#     known-reflexive set — eliminates "se pot", "se face" FPs.
# =====================================================

import spacy
import json
import re
import math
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
OUTPUT_FILE = "predictions_v4_final.csv"
N_WORKERS = 6

# Match threshold for the lexicon-based index.
# With lexicon entries (precise headwords) we can be less strict.
LEXICON_MATCH_THRESHOLD = 0.70

# Match threshold for the Expr-based index (from internalRep #Expr.#).
# These are precise expressions so we trust them equally.
EXPR_MATCH_THRESHOLD = 0.70

# Whether bare IRV candidates need DexOnline confirmation.
# True = require the reflexive verb to also match in lexicon/expr/internalRep.
# This eliminates most FPs from common reflexive verbs used literally.
IRV_REQUIRE_DEXONLINE = True

# =====================================================
# Load SpaCy
# =====================================================
nlp = spacy.load("ro_core_news_lg")

# =====================================================
# Robust text normalization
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
    text = text.replace('\xa0', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# =====================================================
# Short function words to skip during matching
# =====================================================
_STOPWORDS_FOR_LOOKUP = {
    'a', 'al', 'ale', 'ai', 'o', 'un', 'una', 'unor',
    'de', 'la', 'în', 'pe', 'cu', 'din', 'prin', 'sub',
    'și', 'sau', 'ca', 'că', 'ce', 'cum', 'nu', 'ne',
    'mai', 'tot', 'fi', 'e', 'este', 'sunt', 'era', 'fost',
    'i', 'l', 'le', 'li', 'mi', 'ni', 'vi', 'i-', 'l-',
    's-', '-i', '-l', '-o', 'c', 'u',
}

_MIN_INDEX_LEN = 2  # minimum word length to index


# =====================================================
# Load DexOnline JSON — build THREE resources:
#   1. Lexicon inverted index   (multi-word headwords)
#   2. Expr inverted index      (#Expr.# phrases)
#   3. Known-reflexive verb set (#Refl.# tag)
# =====================================================
print("Loading Dexonline JSON …")
t0 = time.time()

with open(DEXONLINE_FILE, "r", encoding="utf-8") as f:
    dex_data = json.load(f)

# ── 1. LEXICON INDEX — multi-word headwords ──────────────────────
# These are precise dictionary headwords like "a arunca praf în ochi"
lexicon_entries: list[str] = []
_seen_lexicons = set()

for entry in dex_data["Definition"]:
    lex = normalize_text(entry.get("lexicon", ""))
    if lex and ' ' in lex and lex not in _seen_lexicons:
        _seen_lexicons.add(lex)
        lexicon_entries.append(lex)

print(f"  Lexicon entries (multi-word, dedup): {len(lexicon_entries)}")

lexicon_inverted: dict[str, set[int]] = defaultdict(set)
for idx, lex_text in enumerate(lexicon_entries):
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', lex_text)
    for w in words:
        if len(w) >= _MIN_INDEX_LEN:
            lexicon_inverted[w].add(idx)

# Also build a set-of-content-words representation for exact matching
lexicon_word_sets: list[frozenset] = []
for lex_text in lexicon_entries:
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', lex_text)
    content = frozenset(
        w for w in words
        if len(w) >= _MIN_INDEX_LEN and w not in _STOPWORDS_FOR_LOOKUP
    )
    lexicon_word_sets.append(content)

print(f"  Lexicon inverted index: {len(lexicon_inverted)} unique tokens")

# ── 2. EXPR INDEX — expressions from #Expr.# tags ───────────────
# Inside internalRep, editors mark MWE expressions like:
#   #Expr.# $A face abstracție de...$
#   #Expr.# @A lua act de ceva@
expr_entries: list[str] = []
_seen_exprs = set()

for entry in dex_data["Definition"]:
    rep = entry.get("internalRep", "")
    # Extract text between $ or @ after #Expr.#
    for match in re.finditer(r'#Expr\.#\s*[$@]([^$@]+)[$@]', rep):
        raw = match.group(1).strip()
        # Clean up trailing ellipsis, parenthetical notes
        raw = re.sub(r'\.\.\.$', '', raw)
        raw = re.sub(r'\s*\(.*?\)\s*', ' ', raw)
        normed = normalize_text(raw)
        if normed and ' ' in normed and normed not in _seen_exprs:
            _seen_exprs.add(normed)
            expr_entries.append(normed)

print(f"  Expr entries (from #Expr.#, dedup): {len(expr_entries)}")

expr_inverted: dict[str, set[int]] = defaultdict(set)
for idx, expr_text in enumerate(expr_entries):
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', expr_text)
    for w in words:
        if len(w) >= _MIN_INDEX_LEN:
            expr_inverted[w].add(idx)

expr_word_sets: list[frozenset] = []
for expr_text in expr_entries:
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', expr_text)
    content = frozenset(
        w for w in words
        if len(w) >= _MIN_INDEX_LEN and w not in _STOPWORDS_FOR_LOOKUP
    )
    expr_word_sets.append(content)

print(f"  Expr inverted index: {len(expr_inverted)} unique tokens")

# ── 3. KNOWN-REFLEXIVE VERB SET — from #Refl.# tags ─────────────
# Single-word lexicon entries whose definition contains #Refl.#
# These are verbs that legitimately use reflexive ("a se abține")
known_reflexive_verbs: set[str] = set()

for entry in dex_data["Definition"]:
    rep = entry.get("internalRep", "")
    lex = normalize_text(entry.get("lexicon", ""))
    if '#Refl.#' in rep or '#refl.#' in rep:
        if lex and ' ' not in lex and len(lex) > 1:
            known_reflexive_verbs.add(lex)
    # Also check for "a se <verb>" or "a-și <verb>" patterns in internalRep
    # that indicate reflexive usage
    if lex and ' ' not in lex and len(lex) > 1:
        if re.search(r'\ba se ' + re.escape(lex) + r'\b', rep.lower()):
            known_reflexive_verbs.add(lex)

# Also add reflexive verb lemmas from lexicon entries starting with "a se"
for entry in dex_data["Definition"]:
    lex = normalize_text(entry.get("lexicon", ""))
    if lex.startswith("a se "):
        parts = lex.split()
        if len(parts) >= 3:
            verb_lemma = parts[2]  # "a se <verb>"
            if len(verb_lemma) > 1:
                known_reflexive_verbs.add(verb_lemma)
    elif lex.startswith("a-și ") or lex.startswith("a și-"):
        parts = lex.split()
        if len(parts) >= 2:
            verb_lemma = parts[-1] if len(parts[-1]) > 1 else (parts[-2] if len(parts) > 2 else "")
            if verb_lemma:
                known_reflexive_verbs.add(verb_lemma)

print(f"  Known reflexive verbs: {len(known_reflexive_verbs)}")

# ── 5. REFLEXIVE INTERNALREP INDEX ────────────────────────────────
# For IRV validation: build a smaller inverted index from internalRep
# entries that explicitly mention reflexive usage patterns.
# We only index entries that contain "a se <verb>" or "#Refl.#".
refl_internal_entries: list[str] = []
_seen_refl_internal = set()

for entry in dex_data["Definition"]:
    rep = entry.get("internalRep", "")
    lex = normalize_text(entry.get("lexicon", ""))
    # Only index entries that are about reflexive verbs
    if '#Refl.#' in rep or '#refl.#' in rep or 'a se ' in rep.lower() or 'a-și ' in rep.lower():
        normed = normalize_text(rep)
        if normed and normed not in _seen_refl_internal:
            _seen_refl_internal.add(normed)
            refl_internal_entries.append(normed)

print(f"  Reflexive internalRep entries: {len(refl_internal_entries)}")

refl_internal_inverted: dict[str, set[int]] = defaultdict(set)
for idx, entry_text in enumerate(refl_internal_entries):
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', entry_text)
    for w in words:
        if len(w) >= _MIN_INDEX_LEN:
            refl_internal_inverted[w].add(idx)

refl_internal_word_sets: list[frozenset] = []
for entry_text in refl_internal_entries:
    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', entry_text)
    content = frozenset(
        w for w in words
        if len(w) >= _MIN_INDEX_LEN and w not in _STOPWORDS_FOR_LOOKUP
    )
    refl_internal_word_sets.append(content)

print(f"  Reflexive internalRep inverted index: {len(refl_internal_inverted)} unique tokens")

# ── 6. HIGH-FREQUENCY LITERAL REFLEXIVE VERBS ────────────────────
# These common verbs are reflexive in DexOnline but are overwhelmingly
# used in literal/passive sense in running text. A bare "se + verb"
# candidate for these verbs should NOT be auto-accepted.
_LITERAL_REFLEXIVE_LEMMAS = {
    'face', 'oferi', 'organiza', 'realiza', 'stabili', 'folosi',
    'deschide', 'constitui', 'asigura', 'executa', 'elibera',
    'prevedea', 'înțelege', 'găsi', 'păstra', 'trece', 'susține',
    'depune', 'propune', 'transforma', 'ține', 'achita', 'recomanda',
    'transmite', 'scrie', 'supune', 'alege', 'plăti', 'decide',
    'menționa', 'menține', 'da', 'hotărî', 'aproba', 'aplica',
    'acorda', 'efectua', 'utiliza', 'obține', 'calcula', 'impune',
    'anula', 'inaugura', 'sărbători', 'înscrie', 'interna',
    'fixa', 'vedea', 'marca', 'retrage', 'vopsi', 'compensa',
    'curăța', 'îmbunătăți', 'recunoaște', 'continua',
}

print(f"  Literal reflexive blocklist: {len(_LITERAL_REFLEXIVE_LEMMAS)} lemmas")

# Free the raw JSON data
del dex_data

# ── 4. COMMON VID FALLBACK LIST ─────────────────────────────────
# Top PARSEME VID patterns frequently found in Romanian CUPT data
# that may be absent from the lexicon field. Each entry is a set
# of content words (lemma forms) that must ALL appear in the candidate.
_COMMON_VID_PATTERNS: list[tuple[frozenset, str]] = [
    (frozenset({'avea', 'loc'}),        'avea loc'),
    (frozenset({'lua', 'parte'}),       'lua parte'),
    (frozenset({'ține', 'cont'}),       'ține cont'),
    (frozenset({'ține', 'seama'}),      'ține seama'),
    (frozenset({'pune', 'vedere'}),     'pune în vedere'),
    (frozenset({'da', 'seama'}),        'da seama'),
    (frozenset({'face', 'parte'}),      'face parte'),
    (frozenset({'lua', 'act'}),         'lua act'),
    (frozenset({'lua', 'măsuri'}),      'lua măsuri'),
    (frozenset({'lua', 'foc'}),         'lua foc'),
    (frozenset({'lua', 'hotărâre'}),    'lua hotărâre'),
    (frozenset({'da', 'afară'}),        'da afară'),
    (frozenset({'pune', 'acțiune'}),    'pune în acțiune'),
    (frozenset({'pune', 'dispoziție'}), 'pune la dispoziție'),
    (frozenset({'pune', 'vânzare'}),    'pune în vânzare'),
    (frozenset({'pune', 'evidență'}),   'pune în evidență'),
    (frozenset({'pune', 'aplicare'}),   'pune în aplicare'),
    (frozenset({'pune', 'practică'}),   'pune în practică'),
    (frozenset({'pune', 'funcțiune'}),  'pune în funcțiune'),
    (frozenset({'pune', 'bază'}),       'pune bază'),
    (frozenset({'scoate', 'evidență'}), 'scoate în evidență'),
    (frozenset({'scoate', 'rampă'}),    'scoate la rampă'),
    (frozenset({'ieși', 'tipar'}),      'ieși de sub tipar'),
    (frozenset({'sta', 'vorbă'}),       'sta de vorbă'),
    (frozenset({'intra', 'posesie'}),   'intra în posesie'),
    (frozenset({'intra', 'vigoare'}),   'intra în vigoare'),
    (frozenset({'intra', 'grevă'}),     'intra în grevă'),
    (frozenset({'vedea', 'lumina'}),    'vedea lumina'),
    (frozenset({'trage', 'linie'}),     'trage o linie'),
    (frozenset({'trage', 'semnal'}),    'trage semnal'),
    (frozenset({'trage', 'aghioase'}),  'trage la aghioase'),
    (frozenset({'da', 'drumul'}),       'da drumul'),
    (frozenset({'da', 'dovadă'}),       'da dovadă'),
    (frozenset({'da', 'nas'}),          'da nas'),
    (frozenset({'da', 'curs'}),         'da curs'),
    (frozenset({'da', 'seamă'}),        'da seamă'),
    (frozenset({'da', 'foc'}),          'da foc'),
    (frozenset({'face', 'abstracție'}), 'face abstracție'),
    (frozenset({'face', 'față'}),       'face față'),
    (frozenset({'face', 'cunoștință'}), 'face cunoștință'),
    (frozenset({'face', 'praf'}),       'face praf'),
    (frozenset({'face', 'ordine'}),     'face ordine'),
    (frozenset({'face', 'treabă'}),     'face treabă'),
    (frozenset({'trece', 'vedere'}),    'trece cu vederea'),
    (frozenset({'băga', 'seamă'}),      'băga de seamă'),
    (frozenset({'pierde', 'vedere'}),   'pierde din vedere'),
    (frozenset({'urma', 'descrește'}),  'urma descrescător'),
    (frozenset({'reduce', 'tăcere'}),   'reduce la tăcere'),
    (frozenset({'ajunge', 'acord'}),    'ajunge la un acord'),
    (frozenset({'cădea', 'acord'}),     'cădea de acord'),
    # Additional VIDs from error analysis
    (frozenset({'avea', 'vedere'}),     'avea în vedere'),
    (frozenset({'lua', 'calcul'}),      'lua în calcul'),
    (frozenset({'lua', 'ființă'}),      'lua ființă'),
    (frozenset({'lua', 'cunoștință'}),  'lua cunoștință'),
    (frozenset({'lua', 'cuvânt'}),      'lua cuvânt'),
    (frozenset({'lua', 'naștere'}),     'lua naștere'),
    (frozenset({'lua', 'sfârșit'}),     'lua sfârșit'),
    (frozenset({'lua', 'amploare'}),    'lua amploare'),
    (frozenset({'da', 'publicității'}), 'da publicității'),
    (frozenset({'da', 'socoteală'}),    'da socoteală'),
    (frozenset({'da', 'lovitura'}),     'da lovitura'),
    (frozenset({'da', 'piept'}),        'da piept'),
    (frozenset({'ieși', 'evidență'}),   'ieși în evidență'),
    (frozenset({'ieși', 'rampă'}),      'ieși la rampă'),
    (frozenset({'pune', 'capăt'}),      'pune capăt'),
    (frozenset({'pune', 'temei'}),      'pune temei'),
    (frozenset({'pune', 'problema'}),   'pune problema'),
    (frozenset({'pune', 'accent'}),     'pune accent'),
    (frozenset({'face', 'dreptate'}),   'face dreptate'),
    (frozenset({'face', 'loc'}),        'face loc'),
    (frozenset({'face', 'obiect'}),     'face obiect'),
    (frozenset({'face', 'dovada'}),     'face dovada'),
    (frozenset({'face', 'front'}),      'face front'),
    (frozenset({'face', 'haz'}),        'face haz'),
    (frozenset({'ține', 'piept'}),      'ține piept'),
    (frozenset({'ține', 'loc'}),        'ține loc'),
    (frozenset({'ține', 'pas'}),        'ține pas'),
    (frozenset({'trage', 'folos'}),     'trage foloase'),
    (frozenset({'trage', 'spuza'}),     'trage spuza'),
    (frozenset({'pierde', 'teren'}),    'pierde teren'),
    (frozenset({'pierde', 'control'}),  'pierde controlul'),
    (frozenset({'câștiga', 'teren'}),   'câștiga teren'),
    (frozenset({'urma', 'curs'}),       'urma cursul'),
    (frozenset({'avea', 'grijă'}),      'avea grijă'),
    (frozenset({'avea', 'rost'}),       'avea rost'),
    (frozenset({'avea', 'chef'}),       'avea chef'),
    (frozenset({'avea', 'nevoie'}),     'avea nevoie'),
    (frozenset({'avea', 'drept'}),      'avea dreptul'),
    (frozenset({'avea', 'acces'}),      'avea acces'),
    (frozenset({'da', 'buzna'}),        'da buzna'),
    (frozenset({'da', 'dovadă'}),       'da dovadă'),
    (frozenset({'da', 'tonul'}),        'da tonul'),
    (frozenset({'da', 'ordin'}),        'da ordin'),
]

print(f"  Common VID fallback patterns: {len(_COMMON_VID_PATTERNS)}")
print(f"Load time: {time.time() - t0:.1f}s")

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
# Dependency / POS constants
# =====================================================
_OBJ_DEPS = {'obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', 'fixed', 'nmod',
             'advmod'}
_OBJ_POS = {'NOUN', 'PROPN', 'PRON', 'ADJ', 'ADV', 'ADP'}
_AUX_DEPS = {'aux', 'aux:pass', 'cop', 'auxpass'}
_MAX_MWE_CONTENT_WORDS = 6

_SKIP_DEPS = _AUX_DEPS | {'nsubj', 'nsubj:pass'}
_SKIP_POS_IN_PHRASE = {'DET'}
_SUBJECT_PRONOUNS = {'eu', 'tu', 'el', 'ea', 'noi', 'voi', 'ei', 'ele',
                      'sine', 'dumneavoastră', 'mine', 'tine'}


# =====================================================
# Morphological helpers
# =====================================================
def _has_definite_det(token) -> bool:
    morph = token.morph
    if 'Definite=Def' in str(morph):
        has_fixed = any(c.dep_ in ('fixed', 'compound') for c in token.children)
        if not has_fixed:
            return True
    return False


def _is_copulative_verb(token) -> bool:
    return (token.lemma_.lower() in ('fi', 'deveni', 'rămâne', 'părea', 'ajunge')
            or token.dep_ == 'cop')


def _collect_reflexive(verb, doc) -> list:
    reflexives = []
    for child in verb.children:
        if child.dep_ in ('expl:pv', 'expl:pass', 'expl', 'expl:impers'):
            reflexives.append(child)
        elif child.text.lower() in ('se', 'și', 's-', '-se', '-și') and child.dep_ != 'punct':
            reflexives.append(child)
    return reflexives


def _collect_fixed(token, doc) -> list:
    fixed_tokens = []
    for child in token.children:
        if child.dep_ == 'fixed':
            fixed_tokens.append(child)
            for grandchild in child.children:
                if grandchild.dep_ == 'fixed':
                    fixed_tokens.append(grandchild)
    return fixed_tokens


# =====================================================
# Build phrase + lookup words from candidate tokens
# =====================================================
def _build_phrase_and_lookup(tokens_in_span, verb, reflexives, doc):
    ordered = sorted(tokens_in_span, key=lambda t: t.i)
    refl_indices = {t.i for t in reflexives}

    phrase_parts = []
    lookup_words = set()

    for tok in ordered:
        if tok.is_punct or not tok.text.strip():
            continue
        if tok.dep_ in _AUX_DEPS:
            continue
        if (tok.dep_ in ('nsubj', 'nsubj:pass')
                and tok.i not in refl_indices
                and tok.text.lower() not in ('se', 'și', 's-', '-se', '-și')):
            continue
        if tok.text.lower() in _SUBJECT_PRONOUNS and tok.i not in refl_indices:
            continue
        if tok.pos_ in _SKIP_POS_IN_PHRASE and tok.dep_ != 'fixed':
            continue

        phrase_parts.append(tok.text)

        lemma_n = normalize_text(tok.lemma_)
        form_n = normalize_text(tok.text)

        if lemma_n not in _STOPWORDS_FOR_LOOKUP:
            lookup_words.add(lemma_n)
        if form_n not in _STOPWORDS_FOR_LOOKUP:
            lookup_words.add(form_n)

    verb_lemma = normalize_text(verb.lemma_)
    if verb_lemma not in _STOPWORDS_FOR_LOOKUP:
        lookup_words.add(verb_lemma)

    phrase = ' '.join(phrase_parts)
    return phrase, lookup_words


# =====================================================
# Candidate detection
# =====================================================
def detect_verbal_mwe(doc):
    """
    Detect verbal MWE candidates from a parsed sentence.

    Returns a list of (phrase, lookup_words, is_irv_only, needs_confirmation) tuples.
    - is_irv_only: bare reflexive candidates.
    - needs_confirmation: True if the IRV verb is in the literal-blocklist
      and must be confirmed via DexOnline (not auto-accepted).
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

        child_deps_to_check = _OBJ_DEPS
        if _is_copulative_verb(verb):
            child_deps_to_check = child_deps_to_check | {'nsubj', 'nsubj:pass'}

        for child in verb.children:
            if child.dep_ not in child_deps_to_check:
                continue
            if child.pos_ not in _OBJ_POS:
                continue

            # Skip definite nouns (literal usage heuristic)
            if (child.pos_ in ('NOUN', 'PROPN')
                    and child.dep_ in ('obj', 'dobj', 'iobj')
                    and _has_definite_det(child)):
                continue

            obj_indices = [t.i for t in child.subtree]
            if not obj_indices:
                continue

            fixed_extras = _collect_fixed(child, doc)
            obj_indices.extend(t.i for t in fixed_extras)

            # V4 NEW: Also collect fixed children of the verb itself
            verb_fixed = _collect_fixed(verb, doc)
            obj_indices.extend(t.i for t in verb_fixed)

            refl_indices = [t.i for t in reflexives]

            indices = (
                [verb.i]
                + [t.i for t in auxs]
                + refl_indices
                + obj_indices
            )
            span_start = min(indices)
            span_end = max(indices) + 1

            key = (span_start, span_end)
            if key in seen_spans:
                continue
            seen_spans.add(key)

            span_tokens = [doc[i] for i in range(span_start, span_end)]
            phrase, lookup_words = _build_phrase_and_lookup(
                span_tokens, verb, reflexives, doc
            )

            if len(lookup_words) < 2:
                continue

            content_count = sum(
                1 for p in phrase.split()
                if p.lower() not in _STOPWORDS_FOR_LOOKUP
            )
            if content_count > _MAX_MWE_CONTENT_WORDS:
                continue

            if lookup_words and phrase:
                candidates.append((phrase, lookup_words, False, False))

        # ── Bare verb+reflexive for IRV ──
        # V4: Only emit if the verb lemma is in the known-reflexive set.
        # Mark whether the verb is in the literal-blocklist so matching
        # can require additional DexOnline confirmation.
        if reflexives:
            verb_lemma = normalize_text(verb.lemma_)
            if verb_lemma in known_reflexive_verbs:
                irv_tokens = [verb] + reflexives
                phrase, lookup_words = _build_phrase_and_lookup(
                    irv_tokens, verb, reflexives, doc
                )
                key_irv = (verb.i, verb.i + 1, 'irv')
                if key_irv not in seen_spans and phrase:
                    seen_spans.add(key_irv)
                    # If verb is in the literal-blocklist, mark as
                    # needs_confirmation so it won't be auto-accepted.
                    needs_conf = verb_lemma in _LITERAL_REFLEXIVE_LEMMAS
                    candidates.append((phrase, lookup_words, True, needs_conf))

    return candidates


# =====================================================
# Matching: inverted-index lookup with threshold
# =====================================================
def _match_inverted(lookup_words, inv_index, entry_word_sets, threshold):
    """
    Check if lookup_words match any entry in the given inverted index.
    Returns (matched: bool, best_score: float).
    """
    if not lookup_words:
        return False, 0.0

    n = len(lookup_words)
    # V4 CHANGE: use ceil and require at least 2 words to match
    required = max(2, math.ceil(n * threshold))

    word_sets = []
    for w in lookup_words:
        if w in inv_index:
            word_sets.append(inv_index[w])

    if not word_sets:
        return False, 0.0

    # If we have enough word sets and require all → fast intersect
    if required >= n and len(word_sets) == n:
        common = word_sets[0]
        for s in word_sets[1:]:
            common = common & s
            if not common:
                break
        if common:
            return True, 1.0
        return False, 0.0

    # General path: count per-entry hits
    entry_hits: dict[int, int] = {}
    for s in word_sets:
        for entry_idx in s:
            entry_hits[entry_idx] = entry_hits.get(entry_idx, 0) + 1

    if entry_hits:
        max_hits = max(entry_hits.values())
        score = max_hits / n
        if score >= threshold and max_hits >= 2:
            return True, score

    return False, 0.0


def _match_common_vids(lookup_words):
    """Check candidate lookup words against the common VID fallback list."""
    for pattern_words, pattern_name in _COMMON_VID_PATTERNS:
        if pattern_words.issubset(lookup_words):
            return True, pattern_name
    return False, ""


# =====================================================
# Main MWE detection: combine all matching strategies
# =====================================================
def is_mwe_in_dexonline(candidates):
    """
    For each candidate, try matching against (in order):
      1. Common VID fallback list (exact subset match)
      2. Lexicon inverted index (multi-word headwords)
      3. Expr inverted index (#Expr.# expressions)
      4. For IRV-only candidates:
         a) If verb NOT in literal-blocklist → auto-accept (known reflexive)
         b) If verb IS in literal-blocklist → require reflexive-internalRep
            match to confirm it's genuinely an IRV, not passive/literal.

    Returns (found: bool, phrase: str).
    """
    best_score = 0.0
    best_phrase = ""

    for phrase, lookup_words, is_irv_only, needs_confirmation in candidates:
        if not lookup_words:
            continue

        # ── Strategy 1: Common VID patterns (exact subset match) ──
        vid_match, vid_name = _match_common_vids(lookup_words)
        if vid_match:
            return True, phrase

        # ── Strategy 2: Lexicon inverted index ──
        lex_match, lex_score = _match_inverted(
            lookup_words, lexicon_inverted, lexicon_word_sets,
            LEXICON_MATCH_THRESHOLD
        )
        if lex_match:
            return True, phrase

        # ── Strategy 3: Expr inverted index ──
        expr_match, expr_score = _match_inverted(
            lookup_words, expr_inverted, expr_word_sets,
            EXPR_MATCH_THRESHOLD
        )
        if expr_match:
            return True, phrase

        # ── Strategy 4: IRV handling ──
        if is_irv_only:
            if not needs_confirmation:
                # Verb is in known_reflexive_verbs and NOT in the
                # literal-blocklist → trust it as a genuine IRV.
                return True, phrase
            else:
                # Verb is a common literal reflexive (e.g. "face", "oferi").
                # Only accept if the reflexive form matches in the
                # reflexive-specific internalRep index.
                if IRV_REQUIRE_DEXONLINE:
                    refl_match, _ = _match_inverted(
                        lookup_words, refl_internal_inverted,
                        refl_internal_word_sets, 0.70
                    )
                    if refl_match:
                        return True, phrase
                    # else: skip this candidate, likely literal usage
                else:
                    return True, phrase

        # Track best partial score for potential fallback
        local_best = max(lex_score, expr_score)
        if local_best > best_score:
            best_score = local_best
            best_phrase = phrase

    return False, ""


# =====================================================
# Process a single sentence
# =====================================================
def process_sentence(data):
    sent_id, tokens, vid = data

    text = " ".join(tokens)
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

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    print("\n========== Results V4 ==========")
    print(f"Lexicon threshold : {LEXICON_MATCH_THRESHOLD}")
    print(f"Expr threshold    : {EXPR_MATCH_THRESHOLD}")
    print(f"Known refl. verbs : {len(known_reflexive_verbs)}")
    print(f"Common VID list   : {len(_COMMON_VID_PATTERNS)}")
    print(f"IRV require dex   : {IRV_REQUIRE_DEXONLINE}")
    print(f"Literal blocklist : {len(_LITERAL_REFLEXIVE_LEMMAS)}")
    print(f"Refl. internalRep : {len(refl_internal_entries)}")
    print(f"Accuracy          : {acc:.4f}")
    print(f"F1                : {f1:.4f}")
    print(f"Precision         : {prec:.4f}")
    print(f"Recall            : {rec:.4f}")
    print("\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["NON-MWE", "MWE"]))



# ========== Results V4 ==========
# Lexicon threshold : 0.7
# Expr threshold    : 0.7
# Known refl. verbs : 2480
# Common VID list   : 50
# Accuracy          : 0.9288
# F1                : 0.6813
# Precision         : 0.6046
# Recall            : 0.7804

# Detailed report:
#               precision    recall  f1-score   support

#      NON-MWE       0.98      0.94      0.96     34358
#          MWE       0.60      0.78      0.68      3711

#     accuracy                           0.93     38069
#    macro avg       0.79      0.86      0.82     38069
# weighted avg       0.94      0.93      0.93     38069