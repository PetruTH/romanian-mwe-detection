#!/usr/bin/env python3
"""
Flask UI for Romanian Verbal MWE Detection & Simplification
=============================================================

Extends the existing identification UI with:
  - Simplification button per detected VID (using configurable LLM)
  - Golden in-domain dataset browser with baseline comparison
  - Out-of-domain dataset browser

Default LLM: Azure OpenAI (gpt-5.4).
Override via CLI flags:
    python app.py --model-type huggingface --model-name readerbench/RoGPT2-medium
    python app.py --model-type gemini --model-name gemini-2.0-flash
    python app.py --model-type claude --model-name claude-sonnet-4-20250514
    python app.py --model-type local --model-name llama3

Usage:
    python app.py
    python app.py --port 5000
    python app.py --model-type openai --model-name gpt-4o
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import csv
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, render_template_string, request, jsonify

# Heavy ML imports — deferred so --annotation-only works without torch/transformers
torch = None
MWEClassifier = None
LABEL_TO_ID = ID_TO_LABEL = None
normalize_romanian_diacritics = clean_text = None
align_predictions_to_words = None
extract_mwe_spans = None
create_provider = LLMProvider = None


def _load_ml_imports():
    """Import heavy ML modules. Called once from main() when not --annotation-only."""
    global torch, MWEClassifier, LABEL_TO_ID, ID_TO_LABEL
    global normalize_romanian_diacritics, clean_text
    global align_predictions_to_words, extract_mwe_spans
    global create_provider, LLMProvider

    import torch as _torch
    torch = _torch

    from src.models.mwe_classifier import MWEClassifier as _MC
    MWEClassifier = _MC
    from src.data.dataset import LABEL_TO_ID as _L2I, ID_TO_LABEL as _I2L
    LABEL_TO_ID, ID_TO_LABEL = _L2I, _I2L
    from src.data.preprocessing import normalize_romanian_diacritics as _nrd, clean_text as _ct
    normalize_romanian_diacritics, clean_text = _nrd, _ct
    from src.data.tokenization import align_predictions_to_words as _ap
    align_predictions_to_words = _ap
    from src.training.evaluate import extract_mwe_spans as _ems
    extract_mwe_spans = _ems
    from src.llm_providers import create_provider as _cp, LLMProvider as _LP
    create_provider, LLMProvider = _cp, _LP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────
GOLDEN_JSONL = PROJECT_ROOT / "outputs" / "vid_golden" / "golden_vid_simplifications.jsonl"
BASELINES_DIR = PROJECT_ROOT / "outputs" / "baselines"
OOD_CSV = PROJECT_ROOT / "outputs" / "out_of_domain" / "ood_vid_simplifications_gpt-5.4.csv"
ANNOTATIONS_DIR = PROJECT_ROOT / "outputs" / "annotations"

# ─── Text utilities ──────────────────────────────────────────────────────

def split_sentences(text):
    text = clean_text(text)
    text = normalize_romanian_diacritics(text)
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?…»"])\s+(?=[A-ZĂÂÎȘȚ„«])', text)
    expanded = []
    for s in sentences:
        parts = re.split(r'\n\s*\n', s)
        expanded.extend(parts)
    return [s.strip() for s in expanded if s.strip()]


def tokenize_sentence(sentence):
    sentence = normalize_romanian_diacritics(sentence)
    raw_tokens = sentence.split()
    words = []
    for token in raw_tokens:
        parts = re.findall(r"[A-Za-zĂÂÎȘȚăâîșțÃãÉéÓóÚú\-']+|[^\s\w]", token)
        words.extend(parts if parts else [token])
    return words


# ─── RoBERT predictor ────────────────────────────────────────────────────

class RobertPredictor:
    def __init__(self, model_dir: str, device):
        from transformers import AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = MWEClassifier(
            model_name="readerbench/RoBERT-base",
            num_labels=len(LABEL_TO_ID),
            use_lateral_inhibition=False,
            use_adversarial=False,
            dropout_rate=0.1,
            label_smoothing=0.0,
        )
        state_dict_path = os.path.join(model_dir, "model.pt")
        self.model.load_state_dict(torch.load(state_dict_path, map_location=device))
        self.model.to(device)
        self.model.eval()

    def predict(self, words: List[str]) -> dict:
        if not words:
            return {"has_mwe": False, "mwe_spans": []}
        tokenized = self.tokenizer(
            words, is_split_into_words=True, max_length=256,
            truncation=True, padding="max_length", return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs["logits"]
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()[0]
        word_ids = tokenized.word_ids()
        word_labels = align_predictions_to_words(
            predictions=predictions.tolist(), word_ids=word_ids, id_to_label=ID_TO_LABEL,
        )
        word_labels = word_labels[:len(words)]
        mwe_spans = extract_mwe_spans(word_labels)
        span_info = []
        for span in mwe_spans:
            mwe_words = " ".join(words[p] for p in span["positions"] if p < len(words))
            span_info.append({"type": span["type"], "words": mwe_words, "positions": span["positions"]})
        return {"has_mwe": len(mwe_spans) > 0, "mwe_spans": span_info}


# ─── DexOnline predictor ──────────────────────────────────────────────────

class DexOnlinePredictor:
    """Rule-based MWE detection using DexOnline dictionary + SpaCy."""

    _DIACRITICS = str.maketrans({
        'ş': 'ș', 'Ş': 'Ș', 'ţ': 'ț', 'Ţ': 'Ț', 'ã': 'ă', 'Ã': 'Ă',
    })
    _STOPWORDS = {
        'a', 'al', 'ale', 'ai', 'o', 'un', 'una', 'unor',
        'de', 'la', 'în', 'pe', 'cu', 'din', 'prin', 'sub',
        'și', 'sau', 'ca', 'că', 'ce', 'cum', 'nu', 'ne',
        'mai', 'tot', 'fi', 'e', 'este', 'sunt', 'era', 'fost',
        'i', 'l', 'le', 'li', 'mi', 'ni', 'vi', 'i-', 'l-',
        's-', '-i', '-l', '-o', 'c', 'u',
    }
    _MIN_INDEX_LEN = 2
    _OBJ_DEPS = {'obj', 'obl', 'iobj', 'dobj', 'ccomp', 'xcomp', 'fixed', 'nmod', 'advmod'}
    _OBJ_POS = {'NOUN', 'PROPN', 'PRON', 'ADJ', 'ADV', 'ADP'}
    _AUX_DEPS = {'aux', 'aux:pass', 'cop', 'auxpass'}
    _SKIP_POS_IN_PHRASE = {'DET'}
    _SUBJECT_PRONOUNS = {
        'eu', 'tu', 'el', 'ea', 'noi', 'voi', 'ei', 'ele',
        'sine', 'dumneavoastră', 'mine', 'tine',
    }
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
    _COMMON_VID_PATTERNS = [
        (frozenset({'avea', 'loc'}), 'avea loc'),
        (frozenset({'lua', 'parte'}), 'lua parte'),
        (frozenset({'ține', 'cont'}), 'ține cont'),
        (frozenset({'ține', 'seama'}), 'ține seama'),
        (frozenset({'pune', 'vedere'}), 'pune în vedere'),
        (frozenset({'da', 'seama'}), 'da seama'),
        (frozenset({'face', 'parte'}), 'face parte'),
        (frozenset({'lua', 'act'}), 'lua act'),
        (frozenset({'lua', 'măsuri'}), 'lua măsuri'),
        (frozenset({'lua', 'foc'}), 'lua foc'),
        (frozenset({'lua', 'hotărâre'}), 'lua hotărâre'),
        (frozenset({'da', 'afară'}), 'da afară'),
        (frozenset({'pune', 'dispoziție'}), 'pune la dispoziție'),
        (frozenset({'pune', 'evidență'}), 'pune în evidență'),
        (frozenset({'pune', 'aplicare'}), 'pune în aplicare'),
        (frozenset({'pune', 'practică'}), 'pune în practică'),
        (frozenset({'scoate', 'evidență'}), 'scoate în evidență'),
        (frozenset({'sta', 'vorbă'}), 'sta de vorbă'),
        (frozenset({'intra', 'vigoare'}), 'intra în vigoare'),
        (frozenset({'da', 'drumul'}), 'da drumul'),
        (frozenset({'da', 'dovadă'}), 'da dovadă'),
        (frozenset({'da', 'curs'}), 'da curs'),
        (frozenset({'da', 'seamă'}), 'da seamă'),
        (frozenset({'face', 'abstracție'}), 'face abstracție'),
        (frozenset({'face', 'față'}), 'face față'),
        (frozenset({'trece', 'vedere'}), 'trece cu vederea'),
        (frozenset({'băga', 'seamă'}), 'băga de seamă'),
        (frozenset({'pierde', 'vedere'}), 'pierde din vedere'),
        (frozenset({'avea', 'vedere'}), 'avea în vedere'),
        (frozenset({'lua', 'calcul'}), 'lua în calcul'),
        (frozenset({'lua', 'ființă'}), 'lua ființă'),
        (frozenset({'lua', 'naștere'}), 'lua naștere'),
        (frozenset({'lua', 'sfârșit'}), 'lua sfârșit'),
        (frozenset({'lua', 'amploare'}), 'lua amploare'),
        (frozenset({'pune', 'capăt'}), 'pune capăt'),
        (frozenset({'pune', 'accent'}), 'pune accent'),
        (frozenset({'face', 'dreptate'}), 'face dreptate'),
        (frozenset({'face', 'loc'}), 'face loc'),
        (frozenset({'face', 'obiect'}), 'face obiect'),
        (frozenset({'ține', 'piept'}), 'ține piept'),
        (frozenset({'ține', 'loc'}), 'ține loc'),
        (frozenset({'ține', 'pas'}), 'ține pas'),
        (frozenset({'pierde', 'teren'}), 'pierde teren'),
        (frozenset({'avea', 'grijă'}), 'avea grijă'),
        (frozenset({'avea', 'nevoie'}), 'avea nevoie'),
        (frozenset({'avea', 'drept'}), 'avea dreptul'),
        (frozenset({'da', 'buzna'}), 'da buzna'),
    ]

    def __init__(self, definition_json_path: str):
        import spacy
        print("  [DexOnline] Loading SpaCy model …")
        self.nlp = spacy.load("ro_core_news_lg")

        print(f"  [DexOnline] Loading {definition_json_path} …")
        t0 = time.time()
        with open(definition_json_path, "r", encoding="utf-8") as f:
            dex_data = json.load(f)

        self.lexicon_entries = []
        self.lexicon_inverted = defaultdict(set)
        self.lexicon_word_sets = []
        seen = set()
        for entry in dex_data["Definition"]:
            lex = self._norm(entry.get("lexicon", ""))
            if lex and ' ' in lex and lex not in seen:
                seen.add(lex)
                idx = len(self.lexicon_entries)
                self.lexicon_entries.append(lex)
                words = re.split(r'[\s,;:.!?()\[\]{}"\'/\-]+', lex)
                for w in words:
                    if len(w) >= self._MIN_INDEX_LEN:
                        self.lexicon_inverted[w].add(idx)
                content = frozenset(
                    w for w in words
                    if len(w) >= self._MIN_INDEX_LEN and w not in self._STOPWORDS
                )
                self.lexicon_word_sets.append(content)

        self.expr_entries = []
        self.expr_inverted = defaultdict(set)
        self.expr_word_sets = []
        seen_e = set()
        for entry in dex_data["Definition"]:
            rep = entry.get("internalRep", "")
            for match in re.finditer(r'#Expr\.#\s*[$@]([^$@]+)[$@]', rep):
                raw = match.group(1).strip()
                raw = re.sub(r'\.\.\.$$', '', raw)
                raw = re.sub(r'\s*\(.*?\)\s*', ' ', raw)
                normed = self._norm(raw)
                if normed and ' ' in normed and normed not in seen_e:
                    seen_e.add(normed)
                    idx = len(self.expr_entries)
                    self.expr_entries.append(normed)
                    words = re.split(r'[\s,;:.!?()\[\]{}"\'/\-]+', normed)
                    for w in words:
                        if len(w) >= self._MIN_INDEX_LEN:
                            self.expr_inverted[w].add(idx)
                    content = frozenset(
                        w for w in words
                        if len(w) >= self._MIN_INDEX_LEN and w not in self._STOPWORDS
                    )
                    self.expr_word_sets.append(content)

        self.known_reflexive_verbs = set()
        for entry in dex_data["Definition"]:
            rep = entry.get("internalRep", "")
            lex = self._norm(entry.get("lexicon", ""))
            if '#Refl.#' in rep or '#refl.#' in rep:
                if lex and ' ' not in lex and len(lex) > 1:
                    self.known_reflexive_verbs.add(lex)
            if lex and ' ' not in lex and len(lex) > 1:
                if re.search(r'\ba se ' + re.escape(lex) + r'\b', rep.lower()):
                    self.known_reflexive_verbs.add(lex)
            if lex.startswith("a se "):
                parts = lex.split()
                if len(parts) >= 3 and len(parts[2]) > 1:
                    self.known_reflexive_verbs.add(parts[2])
            elif lex.startswith("a-și ") or lex.startswith("a și-"):
                parts = lex.split()
                if len(parts) >= 2:
                    verb_lemma = parts[-1] if len(parts[-1]) > 1 else (parts[-2] if len(parts) > 2 else "")
                    if verb_lemma:
                        self.known_reflexive_verbs.add(verb_lemma)

        self.refl_internal_entries = []
        self.refl_internal_inverted = defaultdict(set)
        self.refl_internal_word_sets = []
        seen_r = set()
        for entry in dex_data["Definition"]:
            rep = entry.get("internalRep", "")
            if '#Refl.#' in rep or '#refl.#' in rep or 'a se ' in rep.lower() or 'a-și ' in rep.lower():
                normed = self._norm(rep)
                if normed and normed not in seen_r:
                    seen_r.add(normed)
                    idx = len(self.refl_internal_entries)
                    self.refl_internal_entries.append(normed)
                    words = re.split(r'[\s,;:.!?()\[\]{}"\'/\-]+', normed)
                    for w in words:
                        if len(w) >= self._MIN_INDEX_LEN:
                            self.refl_internal_inverted[w].add(idx)
                    content = frozenset(
                        w for w in words
                        if len(w) >= self._MIN_INDEX_LEN and w not in self._STOPWORDS
                    )
                    self.refl_internal_word_sets.append(content)

        del dex_data
        print(f"  [DexOnline] Loaded in {time.time()-t0:.1f}s — "
              f"{len(self.lexicon_entries)} lexicon, "
              f"{len(self.expr_entries)} expr, "
              f"{len(self.known_reflexive_verbs)} refl verbs")

    @staticmethod
    def _norm(text: str) -> str:
        text = text.lower()
        text = text.translate(DexOnlinePredictor._DIACRITICS)
        text = text.replace('\xa0', ' ')
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def predict(self, sentence: str) -> dict:
        text = sentence.translate(self._DIACRITICS)
        doc = self.nlp(text)
        candidates = self._detect_verbal_mwe(doc)
        found, detected = self._match_candidates(candidates)
        return {"has_mwe": found, "detected": detected if found else ""}

    def _detect_verbal_mwe(self, doc):
        candidates = []
        seen = set()
        for token in doc:
            if token.pos_ not in ('VERB', 'AUX'):
                continue
            verb = token
            auxs = sorted(
                {t for t in list(verb.lefts) + list(verb.rights) if t.dep_ in self._AUX_DEPS},
                key=lambda t: t.i,
            )
            reflexives = self._collect_reflexive(verb, doc)
            child_deps = self._OBJ_DEPS
            if verb.lemma_.lower() in ('fi', 'deveni', 'rămâne', 'părea', 'ajunge') or verb.dep_ == 'cop':
                child_deps = child_deps | {'nsubj', 'nsubj:pass'}
            for child in verb.children:
                if child.dep_ not in child_deps or child.pos_ not in self._OBJ_POS:
                    continue
                if (child.pos_ in ('NOUN', 'PROPN')
                        and child.dep_ in ('obj', 'dobj', 'iobj')
                        and 'Definite=Def' in str(child.morph)
                        and not any(c.dep_ in ('fixed', 'compound') for c in child.children)):
                    continue
                obj_idx = [t.i for t in child.subtree]
                for fc in child.children:
                    if fc.dep_ == 'fixed':
                        obj_idx.append(fc.i)
                        for gc in fc.children:
                            if gc.dep_ == 'fixed':
                                obj_idx.append(gc.i)
                for vf in verb.children:
                    if vf.dep_ == 'fixed':
                        obj_idx.append(vf.i)
                        for gc in vf.children:
                            if gc.dep_ == 'fixed':
                                obj_idx.append(gc.i)
                refl_idx = [t.i for t in reflexives]
                indices = [verb.i] + [t.i for t in auxs] + refl_idx + obj_idx
                key = (min(indices), max(indices) + 1)
                if key in seen:
                    continue
                seen.add(key)
                span_tokens = [doc[i] for i in range(key[0], key[1])]
                phrase, lookup = self._build_phrase_and_lookup(span_tokens, verb, reflexives)
                if len(lookup) < 2:
                    continue
                content_count = sum(1 for p in phrase.split() if p.lower() not in self._STOPWORDS)
                if content_count > 6:
                    continue
                if lookup and phrase:
                    candidates.append((phrase, lookup, False, False))
            if reflexives:
                verb_lemma = self._norm(verb.lemma_)
                if verb_lemma in self.known_reflexive_verbs:
                    irv_tokens = [verb] + reflexives
                    phrase, lookup = self._build_phrase_and_lookup(irv_tokens, verb, reflexives)
                    key_irv = (verb.i, verb.i + 1, 'irv')
                    if key_irv not in seen and phrase:
                        seen.add(key_irv)
                        needs_conf = verb_lemma in self._LITERAL_REFLEXIVE_LEMMAS
                        candidates.append((phrase, lookup, True, needs_conf))
        return candidates

    def _collect_reflexive(self, verb, doc):
        reflexives = []
        for child in verb.children:
            if child.dep_ in ('expl:pv', 'expl:pass', 'expl', 'expl:impers'):
                reflexives.append(child)
            elif child.text.lower() in ('se', 'și', 's-', '-se', '-și') and child.dep_ != 'punct':
                reflexives.append(child)
        return reflexives

    def _build_phrase_and_lookup(self, tokens_in_span, verb, reflexives):
        ordered = sorted(tokens_in_span, key=lambda t: t.i)
        refl_indices = {t.i for t in reflexives}
        phrase_parts, lookup_words = [], set()
        for tok in ordered:
            if tok.is_punct or not tok.text.strip():
                continue
            if tok.dep_ in self._AUX_DEPS:
                continue
            if (tok.dep_ in ('nsubj', 'nsubj:pass')
                    and tok.i not in refl_indices
                    and tok.text.lower() not in ('se', 'și', 's-', '-se', '-și')):
                continue
            if tok.text.lower() in self._SUBJECT_PRONOUNS and tok.i not in refl_indices:
                continue
            if tok.pos_ in self._SKIP_POS_IN_PHRASE and tok.dep_ != 'fixed':
                continue
            phrase_parts.append(tok.text)
            lemma_n = self._norm(tok.lemma_)
            form_n = self._norm(tok.text)
            if lemma_n not in self._STOPWORDS:
                lookup_words.add(lemma_n)
            if form_n not in self._STOPWORDS:
                lookup_words.add(form_n)
        verb_lemma = self._norm(verb.lemma_)
        if verb_lemma not in self._STOPWORDS:
            lookup_words.add(verb_lemma)
        return ' '.join(phrase_parts), lookup_words

    def _match_inverted(self, lookup, inv_index, word_sets, threshold):
        if not lookup:
            return False, 0.0
        n = len(lookup)
        required = max(2, math.ceil(n * threshold))
        ws = [inv_index[w] for w in lookup if w in inv_index]
        if not ws:
            return False, 0.0
        if required >= n and len(ws) == n:
            common = ws[0]
            for s in ws[1:]:
                common = common & s
                if not common:
                    break
            if common:
                return True, 1.0
            return False, 0.0
        entry_hits = {}
        for s in ws:
            for idx in s:
                entry_hits[idx] = entry_hits.get(idx, 0) + 1
        if entry_hits:
            max_hits = max(entry_hits.values())
            score = max_hits / n
            if score >= threshold and max_hits >= 2:
                return True, score
        return False, 0.0

    def _match_candidates(self, candidates):
        for phrase, lookup, is_irv, needs_conf in candidates:
            if not lookup:
                continue
            for pat_words, pat_name in self._COMMON_VID_PATTERNS:
                if pat_words.issubset(lookup):
                    return True, phrase
            lex_match, _ = self._match_inverted(lookup, self.lexicon_inverted, self.lexicon_word_sets, 0.70)
            if lex_match:
                return True, phrase
            expr_match, _ = self._match_inverted(lookup, self.expr_inverted, self.expr_word_sets, 0.70)
            if expr_match:
                return True, phrase
            if is_irv:
                if not needs_conf:
                    return True, phrase
                else:
                    refl_match, _ = self._match_inverted(
                        lookup, self.refl_internal_inverted, self.refl_internal_word_sets, 0.70
                    )
                    if refl_match:
                        return True, phrase
        return False, ""


# ─── LLM Identification predictor (uses LLMProvider) ────────────────────

SYSTEM_PROMPT_IDENTIFY = """\
You are an expert linguist specializing in Romanian verbal multiword expressions (MWEs).

You will receive a Romanian sentence with hints from TWO automated systems.
Determine whether it contains at least one **verbal MWE**.

You receive hints from:
1. **DexOnline** (rule-based dictionary lookup): ~71% F1, good recall but flags some literal/passive uses.
2. **RoBERT** (fine-tuned neural model): ~94% F1, very accurate but can occasionally miss or hallucinate.

When both agree → strong signal, follow.
When they disagree → apply your own linguistic expertise.
When both say NON-MWE → very likely correct, only override if you see a clear MWE.

Verbal MWE categories:
- **VID**: Verbal Idiom — non-compositional. E.g. "a avea loc", "a lua parte".
- **IRV**: Inherently Reflexive Verb — removing "se" makes verb ungrammatical or changes meaning.
- **LVC.full**: Light verb + predicative noun. E.g. "a lua o decizie".
- **LVC.cause**: Causative light verb. E.g. "a pune în vânzare".

Output EXACTLY one line:
LABEL: MWE | DETECTED: <the MWE text>
or
LABEL: NON-MWE
"""


class LLMIdentificationPredictor:
    """MWE identification using any LLMProvider with RoBERT+DexOnline hints."""

    def __init__(self, provider):
        self.provider = provider

    def predict(self, sentence: str, robert_result: dict, dex_result: dict) -> dict:
        if dex_result.get("has_mwe"):
            dex_text = f'MWE detected — "{dex_result.get("detected", "")}"'
        else:
            dex_text = "NON-MWE"
        if robert_result.get("has_mwe") and robert_result.get("mwe_spans"):
            spans_str = ", ".join(s["words"] for s in robert_result["mwe_spans"])
            rob_text = f'MWE detected — "{spans_str}"'
        elif robert_result.get("has_mwe"):
            rob_text = "MWE detected (no specific span)"
        else:
            rob_text = "NON-MWE"
        r_mwe = robert_result.get("has_mwe", False)
        d_mwe = dex_result.get("has_mwe", False)
        if r_mwe == d_mwe:
            agreement = f"Both systems {'agree: MWE' if r_mwe else 'agree: NON-MWE'}."
        else:
            agreement = "Systems DISAGREE — use your own judgment."
        user_prompt = (
            f"Sentence: {sentence}\n"
            f"DexOnline hint: {dex_text}\n"
            f"RoBERT hint: {rob_text}\n"
            f"Agreement: {agreement}"
        )
        try:
            reply = self.provider.generate_raw(SYSTEM_PROMPT_IDENTIFY, user_prompt)
            return self._parse_response(reply)
        except Exception as e:
            logging.warning(f"LLM identification error: {str(e)[:200]}")
            return {"has_mwe": False, "detected": "", "error": str(e)[:200]}

    @staticmethod
    def _parse_response(text: str) -> dict:
        upper = text.upper()
        if "NON-MWE" in upper or "NON_MWE" in upper or "NONMWE" in upper:
            return {"has_mwe": False, "detected": ""}
        if "MWE" in upper:
            detected = ""
            if "|" in text:
                parts = text.split("|", 1)
                det_part = parts[1].strip()
                if ":" in det_part:
                    detected = det_part.split(":", 1)[1].strip()
                else:
                    detected = det_part
            return {"has_mwe": True, "detected": detected}
        return {"has_mwe": False, "detected": ""}


# ─── Data loaders (cached) ──────────────────────────────────────────────

_golden_cache = None
_baselines_cache = None
_ood_cache = None


def load_golden():
    global _golden_cache
    if _golden_cache is not None:
        return _golden_cache
    if not GOLDEN_JSONL.exists():
        _golden_cache = []
        return _golden_cache
    entries = []
    with open(GOLDEN_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    _golden_cache = entries
    return _golden_cache


def load_baselines():
    global _baselines_cache
    if _baselines_cache is not None:
        return _baselines_cache
    results = {}
    if not BASELINES_DIR.exists():
        _baselines_cache = results
        return results
    for f in sorted(BASELINES_DIR.glob("*_results.json")):
        model_name = f.stem.replace("baseline_", "").replace("_results", "")
        with open(f, "r", encoding="utf-8") as fh:
            results[model_name] = json.load(fh)
    _baselines_cache = results
    return results


def load_ood():
    global _ood_cache
    if _ood_cache is not None:
        return _ood_cache
    if not OOD_CSV.exists():
        _ood_cache = []
        return _ood_cache
    rows = []
    with open(OOD_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    _ood_cache = rows
    return _ood_cache


# ─── Flask app ────────────────────────────────────────────────────────────

app = Flask(__name__)

_robert: Optional[RobertPredictor] = None
_dex: Optional[DexOnlinePredictor] = None
_llm = None
_llm_identify = None
_llm_name: str = "gpt-5.2"
_use_llm_identify: bool = True


# ─── HTML Template ───────────────────────────────────────────────────────

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Romanian VID Detection &amp; Simplification</title>
<style>
  :root {
    --bg: #0f1117; --surface: #1a1d27; --surface2: #242836; --border: #2e3348;
    --accent: #6c5ce7; --accent-light: #a29bfe;
    --green: #00cec9; --green-bg: rgba(0,206,201,.08);
    --red: #fd79a8; --red-bg: rgba(253,121,168,.08);
    --yellow: #fdcb6e; --yellow-bg: rgba(253,203,110,.10);
    --text: #e4e6f0; --text-dim: #8b8fa3;
    --tag-vid: #fd79a8; --tag-irv: #6c5ce7; --tag-lvc: #00cec9;
    --radius: 12px; --shadow: 0 4px 24px rgba(0,0,0,.35);
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family:'Segoe UI',Inter,system-ui,sans-serif; background:var(--bg); color:var(--text); min-height:100vh; }

  nav { display:flex; gap:0; border-bottom:1px solid var(--border); background:var(--surface); position:sticky; top:0; z-index:100; }
  nav a { padding:.85rem 1.5rem; color:var(--text-dim); text-decoration:none; font-size:.88rem; font-weight:600; border-bottom:2px solid transparent; transition:all .2s; cursor:pointer; }
  nav a:hover { color:var(--text); }
  nav a.active { color:var(--accent-light); border-bottom-color:var(--accent-light); }
  .nav-right { margin-left:auto; display:flex; align-items:center; padding-right:1rem; font-size:.78rem; color:var(--text-dim); gap:.4rem; }
  .nav-right .dot { width:6px; height:6px; border-radius:50%; background:var(--green); }

  .page { display:none; max-width:1100px; margin:0 auto; padding:1.5rem 1.25rem 4rem; }
  .page.active { display:block; }
  .page-header { margin-bottom:1.5rem; padding-bottom:1rem; border-bottom:1px solid var(--border); }
  .page-header h1 { font-size:1.5rem; font-weight:700; background:linear-gradient(135deg,var(--accent-light),var(--green)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
  .page-header p { color:var(--text-dim); margin-top:.3rem; font-size:.85rem; }

  .card { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:1.25rem; box-shadow:var(--shadow); margin-bottom:1rem; }
  textarea { width:100%; min-height:100px; background:var(--surface2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:.75rem 1rem; font-size:.92rem; line-height:1.6; resize:vertical; font-family:inherit; }
  textarea:focus { outline:none; border-color:var(--accent); }
  textarea::placeholder { color:var(--text-dim); }

  button { font-family:inherit; cursor:pointer; border:none; border-radius:8px; font-size:.85rem; font-weight:600; padding:.55rem 1.2rem; transition:all .2s; }
  .btn-primary { background:var(--accent); color:#fff; }
  .btn-primary:hover { background:#5b4bd5; }
  .btn-primary:disabled { opacity:.5; cursor:wait; }
  .btn-simplify { background:rgba(0,206,201,.15); color:var(--green); border:1px solid rgba(0,206,201,.3); font-size:.78rem; padding:.4rem .8rem; }
  .btn-simplify:hover { background:rgba(0,206,201,.25); }
  .btn-ghost { background:transparent; color:var(--text-dim); border:1px solid var(--border); }
  .btn-ghost:hover { border-color:var(--text-dim); color:var(--text); }
  .actions { display:flex; justify-content:flex-end; gap:.6rem; margin-top:.75rem; align-items:center; }

  .sentence-card { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:1rem 1.15rem; margin-bottom:.75rem; }
  .sentence-card:hover { border-color:var(--accent); }
  .sentence-idx { font-size:.72rem; font-weight:700; color:var(--text-dim); background:var(--surface2); padding:.15rem .45rem; border-radius:4px; margin-right:.5rem; }
  .sentence-text { font-size:.9rem; line-height:1.6; margin:.5rem 0; }

  .mwe-tag { display:inline-flex; align-items:center; gap:.25rem; font-size:.76rem; padding:.18rem .5rem; border-radius:5px; font-weight:600; margin-right:.3rem; }
  .mwe-tag .type { font-size:.63rem; font-weight:800; text-transform:uppercase; opacity:.85; }
  .mwe-tag.VID { background:rgba(253,121,168,.12); color:var(--tag-vid); }
  .mwe-tag.IRV { background:rgba(108,92,231,.12); color:var(--tag-irv); }
  .mwe-tag.LVC { background:rgba(0,206,201,.12); color:var(--tag-lvc); }

  .simplification-result { margin-top:.5rem; padding:.6rem .8rem; border-radius:8px; background:var(--green-bg); border:1px solid rgba(0,206,201,.2); font-size:.84rem; }
  .simplification-result .lbl { color:var(--green); font-weight:700; font-size:.75rem; text-transform:uppercase; }
  .replacement { color:var(--yellow); font-weight:600; }

  table { width:100%; border-collapse:collapse; font-size:.84rem; margin-top:.5rem; }
  th, td { padding:.55rem .7rem; text-align:left; border-bottom:1px solid var(--border); }
  th { color:var(--text-dim); font-weight:600; font-size:.75rem; text-transform:uppercase; }
  tr:hover td { background:var(--surface2); }

  .metric-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:.75rem; margin-bottom:1rem; }
  .metric-card { background:var(--surface2); border:1px solid var(--border); border-radius:8px; padding:.75rem; text-align:center; }
  .metric-card .value { font-size:1.3rem; font-weight:700; color:var(--accent-light); }
  .metric-card .lbl { font-size:.72rem; color:var(--text-dim); margin-top:.2rem; text-transform:uppercase; }

  .search-bar { display:flex; gap:.5rem; margin-bottom:1rem; align-items:center; }
  .search-bar input { flex:1; background:var(--surface2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:.5rem .8rem; font-size:.85rem; font-family:inherit; }
  .search-bar input:focus { outline:none; border-color:var(--accent); }
  .search-bar select { background:var(--surface2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:.5rem; font-size:.82rem; }

  .pagination { display:flex; gap:.4rem; justify-content:center; margin-top:1rem; align-items:center; }
  .spinner { display:none; width:16px; height:16px; border:2px solid var(--border); border-top-color:var(--accent-light); border-radius:50%; animation:spin .6s linear infinite; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .empty { text-align:center; color:var(--text-dim); padding:2rem; font-size:.9rem; }

  .approach-toggle { padding:.35rem .8rem; border-radius:20px; font-size:.78rem; font-weight:600; border:1px solid var(--border); background:var(--surface2); color:var(--text-dim); cursor:pointer; transition:all .2s; user-select:none; display:inline-flex; align-items:center; gap:.35rem; }
  .approach-toggle.active { border-color:var(--accent); color:var(--text); background:rgba(108,92,231,.15); }
  .approach-toggle.disabled { opacity:.35; cursor:not-allowed; }
  .adot { display:inline-block; width:7px; height:7px; border-radius:50%; }

  .approach-row { display:flex; align-items:flex-start; gap:.6rem; padding:.45rem .7rem; border-radius:8px; background:var(--surface2); margin-top:.35rem; }
  .approach-label { flex-shrink:0; font-size:.7rem; font-weight:800; text-transform:uppercase; letter-spacing:.04em; padding:.18rem .45rem; border-radius:4px; min-width:68px; text-align:center; }
  .approach-label.robert { background:rgba(162,155,254,.15); color:var(--accent-light); }
  .approach-label.dex { background:rgba(253,203,110,.12); color:var(--yellow); }
  .approach-label.gpt { background:rgba(0,206,201,.12); color:var(--green); }
  .approach-verdict { font-size:.82rem; color:var(--text); display:flex; flex-wrap:wrap; align-items:center; gap:.35rem; }
  .verdict-badge { font-size:.68rem; font-weight:700; text-transform:uppercase; padding:.1rem .4rem; border-radius:4px; letter-spacing:.03em; }
  .verdict-badge.mwe { background:var(--green-bg); color:var(--green); }
  .verdict-badge.none { background:var(--surface); color:var(--text-dim); border:1px solid var(--border); }
  .verdict-badge.error { background:var(--red-bg); color:var(--red); }
  .mwe-detected { display:inline-flex; align-items:center; gap:.25rem; font-size:.78rem; padding:.15rem .45rem; border-radius:5px; background:rgba(255,255,255,.06); color:var(--text); border:1px solid var(--border); }

  .bar-row { display:flex; align-items:center; gap:.5rem; margin:.25rem 0; }
  .bar-label { font-size:.8rem; font-weight:600; min-width:120px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .bar-track { flex:1; background:var(--surface2); border-radius:4px; height:16px; overflow:hidden; }
  .bar-fill { height:100%; border-radius:4px; }
  .bar-count { font-size:.75rem; color:var(--text-dim); min-width:50px; text-align:right; }

  ::-webkit-scrollbar { width:6px; }
  ::-webkit-scrollbar-track { background:var(--bg); }
  ::-webkit-scrollbar-thumb { background:var(--border); border-radius:3px; }
</style>
</head>
<body>

<nav>
  <a class="active" onclick="showPage('identify',this)">🔍 Identify &amp; Simplify</a>
  <a onclick="showPage('golden',this)">📊 Golden Dataset</a>
  <a onclick="showPage('ood',this)">📑 Out-of-Domain</a>
  <a href="/annotate" style="margin-left:auto;">✏️ Annotate</a>
  <div class="nav-right"><div class="dot"></div><span>{{ model_name }}</span></div>
</nav>

<!-- PAGE 1: Identify & Simplify -->
<div class="page active" id="page-identify">
  <div class="page-header">
    <h1>Identify &amp; Simplify VIDs</h1>
    <p>Enter Romanian text → RoBERT + DexOnline + {{ model_name }} detect MWEs → Simplify each VID with {{ model_name }}</p>
  </div>
  <div class="card">
    <textarea id="inputText" placeholder="Paste Romanian text here… e.g. Maria se uită la televizor și nu ia în seamă pe nimeni."></textarea>
    <div class="actions">
      <div class="spinner" id="sp1"></div>
      <button class="btn-ghost" onclick="document.getElementById('inputText').value='';document.getElementById('idRes').innerHTML='';">Clear</button>
      <button class="btn-primary" id="btnId" onclick="doIdentify()">🔎 Analyze</button>
    </div>
    <div style="display:flex;gap:.5rem;margin-top:.75rem;flex-wrap:wrap;" id="approachBar">
      <div class="approach-toggle active" data-approach="robert" onclick="toggleApproach(this)"><span class="adot" style="background:var(--accent-light);"></span>RoBERT</div>
      <div class="approach-toggle active" id="togDex" data-approach="dexonline" onclick="toggleApproach(this)"><span class="adot" style="background:var(--yellow);"></span>DexOnline</div>
      <div class="approach-toggle active" id="togGpt" data-approach="gpt52" onclick="toggleApproach(this)"><span class="adot" style="background:var(--green);"></span><span id="llmTogLabel">LLM + Hints</span></div>
    </div>
    <div id="statusBar" style="margin-top:.5rem;font-size:.78rem;color:var(--text-dim);display:flex;gap:1rem;flex-wrap:wrap;"></div>
  </div>
  <div id="idRes"></div>
</div>

<!-- PAGE 2: Golden Dataset -->
<div class="page" id="page-golden">
  <div class="page-header">
    <h1>Golden In-Domain Dataset</h1>
    <p>Browse the golden VID simplification dataset and compare baseline results</p>
  </div>
  <div id="goldenC"><div class="empty">Loading…</div></div>
</div>

<!-- PAGE 3: Out-of-Domain -->
<div class="page" id="page-ood">
  <div class="page-header">
    <h1>Out-of-Domain Analysis</h1>
    <p>VIDs detected by RoBERT in out-of-domain text, simplified with GPT-5.4</p>
  </div>
  <div id="oodC"><div class="empty">Loading…</div></div>
</div>

<script>
const ASTATE = { robert: true, dexonline: true, gpt52: true };
let AVAIL = { robert: true, dexonline: true, gpt52: true };

function initStatus(s) {
  AVAIL = s;
  const bar = document.getElementById('statusBar');
  bar.innerHTML = [
    si('RoBERT', s.robert), si('DexOnline', s.dexonline), si(s.llm_name+' (identify)', s.llm_identify), si(s.llm_name+' (simplify)', s.llm)
  ].join('');
  document.getElementById('llmTogLabel').textContent = s.llm_name + ' + Hints';
  if (!s.dexonline) { document.getElementById('togDex').classList.add('disabled'); ASTATE.dexonline=false; document.getElementById('togDex').classList.remove('active'); }
  if (!s.llm_identify) { document.getElementById('togGpt').classList.add('disabled'); ASTATE.gpt52=false; document.getElementById('togGpt').classList.remove('active'); }
}
function si(name, on) { return `<span style="display:flex;align-items:center;gap:.3rem;"><span style="width:6px;height:6px;border-radius:50%;background:${on?'var(--green)':'var(--red)'}"></span>${name} ${on?'ready':'off'}</span>`; }
function toggleApproach(el) { const a=el.dataset.approach; if(!AVAIL[a])return; ASTATE[a]=!ASTATE[a]; el.classList.toggle('active',ASTATE[a]); }

fetch('/api/status').then(r=>r.json()).then(d=>initStatus(d));

function showPage(n,el){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('nav a').forEach(a=>a.classList.remove('active'));
  document.getElementById('page-'+n).classList.add('active');
  if(el)el.classList.add('active');
  if(n==='golden'&&!window._gL){loadGolden();window._gL=1;}
  if(n==='ood'&&!window._oL){loadOOD();window._oL=1;}
}
function esc(t){const d=document.createElement('div');d.textContent=t;return d.innerHTML;}

/* ── Identify (3 approaches) ── */
async function doIdentify(){
  const text=document.getElementById('inputText').value.trim();
  if(!text)return;
  const approaches=Object.keys(ASTATE).filter(k=>ASTATE[k]&&AVAIL[k]);
  if(!approaches.length){alert('Select at least one approach.');return;}
  const btn=document.getElementById('btnId'),sp=document.getElementById('sp1');
  btn.disabled=true;sp.style.display='inline-block';
  document.getElementById('idRes').innerHTML='';
  try{
    const r=await fetch('/api/identify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,approaches})});
    const d=await r.json();
    renderId(d.results,approaches);
  }catch(e){document.getElementById('idRes').innerHTML='<div class="empty">⚠️ Server error.</div>';}
  finally{btn.disabled=false;sp.style.display='none';}
}

function renderId(results,approaches){
  const c=document.getElementById('idRes');
  if(!results||!results.length){c.innerHTML='<div class="empty">No sentences found.</div>';return;}

  // Stats
  const stats={};
  approaches.forEach(a=>{stats[a]=results.filter(r=>r[a]&&r[a].has_mwe).length;});
  const llmLabel = AVAIL.llm_name || 'LLM';
  const labels={robert:'RoBERT',dexonline:'DexOnline',gpt52:llmLabel};
  const statsStr=approaches.map(a=>`${labels[a]||a}: ${stats[a]}`).join(' · ');

  let h=`<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.75rem;"><h2 style="font-size:1.05rem;font-weight:600;">Results</h2><span style="font-size:.8rem;color:var(--text-dim);background:var(--surface2);padding:.25rem .6rem;border-radius:20px;">${results.length} sentences · ${statsStr}</span></div>`;

  results.forEach((r,ri)=>{
    h+=`<div class="sentence-card"><span class="sentence-idx">#${ri+1}</span><div class="sentence-text">${esc(r.sentence)}</div><div style="margin-top:.5rem;display:flex;flex-direction:column;gap:.35rem;">`;

    // Collect all VID expressions for simplify buttons
    let vidExprs = [];

    approaches.forEach(a=>{
      const res=r[a];
      const lcls=a==='gpt52'?'gpt':(a==='dexonline'?'dex':'robert');
      const lname=a==='gpt52'?(AVAIL.llm_name||'LLM'):(a==='dexonline'?'DexOnline':'RoBERT');

      h+=`<div class="approach-row"><span class="approach-label ${lcls}">${lname}</span><div class="approach-verdict">`;
      if(!res){
        h+='<span class="verdict-badge error">N/A</span>';
      } else if(res.error){
        h+=`<span class="verdict-badge error">Error</span><span style="font-size:.76rem;color:var(--text-dim)">${esc(res.error)}</span>`;
      } else if(res.has_mwe){
        h+='<span class="verdict-badge mwe">MWE</span>';
        if(res.mwe_spans&&res.mwe_spans.length>0){
          res.mwe_spans.forEach(s=>{
            const tc=['VID','IRV'].includes(s.type)?s.type:(s.type.startsWith('LVC')?'LVC':'');
            h+=`<span class="mwe-tag ${tc}"><span class="type">${s.type}</span> ${esc(s.words)}</span>`;
            if(s.type==='VID' && !vidExprs.includes(s.words)) vidExprs.push(s.words);
          });
        }
        if(res.detected){
          h+=`<span class="mwe-detected">${esc(res.detected)}</span>`;
        }
      } else {
        h+='<span class="verdict-badge none">No MWE</span>';
      }
      h+='</div></div>';
    });

    h+='</div>';

    // Simplify buttons for VID expressions found across all approaches
    if(vidExprs.length>0){
      h+='<div style="margin-top:.5rem;padding-top:.5rem;border-top:1px solid var(--border);">';
      vidExprs.forEach((ve,si)=>{
        const sen=esc(r.sentence).replace(/'/g,"\\'");
        const vid=esc(ve).replace(/'/g,"\\'");
        h+=`<button class="btn-simplify" style="margin-right:.4rem;margin-bottom:.3rem;" onclick="doSimplify(this,'${sen}','${vid}',${ri},${si})">✨ Simplify "${esc(ve)}"</button>`;
        h+=`<div id="sm-${ri}-${si}"></div>`;
      });
      h+='</div>';
    }

    h+='</div>';
  });
  c.innerHTML=h;
}

async function doSimplify(btn,sentence,vidExpr,ri,si){
  btn.disabled=true;btn.textContent='⏳ …';
  const tgt=document.getElementById(`sm-${ri}-${si}`);
  try{
    const r=await fetch('/api/simplify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sentence,vid_expression:vidExpr})});
    const d=await r.json();
    if(d.simplified_sentence){
      tgt.innerHTML=`<div class="simplification-result"><div class="lbl">Simplified</div><div>Replacement: <span class="replacement">${esc(d.replacement_text||'?')}</span></div><div style="margin-top:.3rem;">${esc(d.simplified_sentence)}</div></div>`;
    }else{
      tgt.innerHTML='<div class="simplification-result" style="border-color:var(--red);"><div class="lbl" style="color:var(--red);">Failed</div><div>'+esc(d.error||'Could not parse response.')+'</div></div>';
    }
  }catch(e){tgt.innerHTML='<div class="simplification-result" style="border-color:var(--red);"><div class="lbl" style="color:var(--red);">Error</div></div>';}
  finally{btn.disabled=false;btn.textContent='✨ Simplify "'+vidExpr+'"';}
}

document.getElementById('inputText').addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')doIdentify();});

/* ── Golden ── */
let GD=null,gPage=0;const GPP=30;

async function loadGolden(){
  try{const r=await fetch('/api/golden');GD=await r.json();renderGolden();}
  catch(e){document.getElementById('goldenC').innerHTML='<div class="empty">⚠️ Could not load.</div>';}
}

function renderGolden(){
  const c=document.getElementById('goldenC'),d=GD;
  if(!d)return;
  let h='<div class="metric-grid">';
  h+=mc(d.total_variants,'Total Variants')+mc(d.unique_samples,'Unique Samples')+mc(d.avg_overall.toFixed(2),'Avg Score (Rank-1)');
  h+='</div>';

  // Baselines
  if(d.baselines&&Object.keys(d.baselines).length){
    const mk=['exact_match_replacement','exact_match_sentence','soft_match_replacement','single_verb_rate','valid_json_rate'];
    h+='<div class="card"><h3 style="font-size:.95rem;margin-bottom:.5rem;">Baseline Comparison</h3><table><thead><tr><th>Model</th>';
    mk.forEach(k=>h+=`<th>${k.replace(/_/g,' ')}</th>`);
    h+='</tr></thead><tbody>';
    Object.entries(d.baselines).sort().forEach(([n,info])=>{
      const m=info.metrics||info;
      h+=`<tr><td style="font-weight:600;">${esc(n)}</td>`;
      mk.forEach(k=>h+=`<td>${m[k]!==undefined?m[k]+'%':'-'}</td>`);
      h+='</tr>';
    });
    h+='</tbody></table></div>';
  }

  // Source model dist
  if(d.source_model_dist){
    h+='<div class="card"><h3 style="font-size:.95rem;margin-bottom:.5rem;">Best Variant by Source Model</h3>';
    Object.entries(d.source_model_dist).forEach(([m,cnt])=>{
      const pct=(cnt/d.unique_samples*100).toFixed(1);
      h+=`<div class="bar-row"><span class="bar-label">${esc(m)}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:var(--accent);"></div></div><span class="bar-count">${cnt} (${pct}%)</span></div>`;
    });
    h+='</div>';
  }

  // Browser
  h+='<div class="card"><h3 style="font-size:.95rem;margin-bottom:.5rem;">Browse Samples</h3>';
  h+='<div class="search-bar"><input id="gS" placeholder="Search VID, sentence..." oninput="fG()"/>';
  h+='<select id="gR" onchange="fG()"><option value="1">Rank 1 only</option><option value="all">All variants</option></select></div>';
  h+='<div id="gSmp"></div><div class="pagination" id="gP"></div></div>';
  c.innerHTML=h;
  fG();
}

function mc(v,l){return`<div class="metric-card"><div class="value">${v}</div><div class="lbl">${l}</div></div>`;}

function fG(){gPage=0;rGS();}

function rGS(){
  if(!GD||!GD.samples)return;
  const search=(document.getElementById('gS')?.value||'').toLowerCase();
  const rf=document.getElementById('gR')?.value||'1';
  let f=GD.samples;
  if(rf==='1')f=f.filter(s=>s.variant_rank===1);
  if(search)f=f.filter(s=>(s.vid_expression||'').toLowerCase().includes(search)||(s.original_sentence||'').toLowerCase().includes(search)||(s.replacement_text||'').toLowerCase().includes(search));
  const total=f.length,start=gPage*GPP,page=f.slice(start,start+GPP);
  const sc=document.getElementById('gSmp');
  if(!page.length){sc.innerHTML='<div class="empty">No matching samples.</div>';document.getElementById('gP').innerHTML='';return;}
  let h='<table><thead><tr><th>ID</th><th>VID</th><th>Replacement</th><th>Score</th><th>Model</th></tr></thead><tbody>';
  page.forEach(s=>{
    h+=`<tr style="cursor:pointer;" onclick="sgD('${s.sample_id}')"><td>${esc(s.sample_id)}</td><td>${esc(s.vid_expression||'')}</td><td><span class="replacement">${esc(s.replacement_text||'')}</span></td><td>${(s.avg_overall||0).toFixed(2)}</td><td>${esc(s.source_model||'')}</td></tr>`;
  });
  h+='</tbody></table>';
  sc.innerHTML=h;
  const pc=document.getElementById('gP'),pages=Math.ceil(total/GPP);
  let ph='';
  if(gPage>0)ph+=`<button class="btn-ghost" onclick="gPage--;rGS();">◀ Prev</button>`;
  ph+=`<span style="font-size:.8rem;color:var(--text-dim);padding:.3rem .5rem;">${start+1}–${Math.min(start+GPP,total)} of ${total}</span>`;
  if(gPage<pages-1)ph+=`<button class="btn-ghost" onclick="gPage++;rGS();">Next ▶</button>`;
  pc.innerHTML=ph;
}

function sgD(sid){
  if(!GD||!GD.samples)return;
  const vs=GD.samples.filter(s=>s.sample_id===sid);
  if(!vs.length)return;
  const v=vs[0];
  let h=`<div class="card" style="border-color:var(--accent);margin-bottom:.5rem;">
    <h3 style="font-size:.9rem;color:var(--accent-light);">Detail: ${esc(sid)}</h3>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-top:.5rem;">
      <div><h4 style="font-size:.78rem;color:var(--text-dim);text-transform:uppercase;">Original</h4><p style="font-size:.85rem;line-height:1.5;">${esc(v.original_sentence||'')}</p><p style="color:var(--yellow);margin-top:.3rem;font-size:.83rem;">VID: "${esc(v.vid_expression||'')}"</p></div>
      <div><h4 style="font-size:.78rem;color:var(--text-dim);text-transform:uppercase;">Simplified</h4><p style="font-size:.85rem;line-height:1.5;">${esc(v.simplified_sentence||'')}</p><p style="color:var(--green);margin-top:.3rem;font-size:.83rem;">→ ${esc(v.replacement_text||'')}</p></div>
    </div>`;
  if(vs.length>1){
    h+='<table style="margin-top:.5rem;"><thead><tr><th>Rank</th><th>Model</th><th>Replacement</th><th>Score</th></tr></thead><tbody>';
    vs.forEach(vv=>{h+=`<tr><td>${vv.variant_rank}</td><td>${esc(vv.source_model||'')}</td><td>${esc(vv.replacement_text||'')}</td><td>${(vv.avg_overall||0).toFixed(2)}</td></tr>`;});
    h+='</tbody></table>';
  }
  h+='</div>';
  document.getElementById('gSmp').innerHTML=h+document.getElementById('gSmp').innerHTML;
}

/* ── OOD ── */
let OD=null,oPage=0;const OPP=30;

async function loadOOD(){
  try{const r=await fetch('/api/ood');OD=await r.json();renderOOD();}
  catch(e){document.getElementById('oodC').innerHTML='<div class="empty">⚠️ Could not load.</div>';}
}

function renderOOD(){
  const c=document.getElementById('oodC'),d=OD;
  if(!d||!d.samples){c.innerHTML='<div class="empty">No OOD data.</div>';return;}
  let h='<div class="metric-grid">';
  h+=mc(d.total,'Total Samples')+mc(d.unique_vids,'Unique VIDs')+mc(d.valid_json_pct+'%','Valid JSON')+mc(d.single_verb_pct+'%','Single Verb');
  h+='</div>';

  if(d.top_vids){
    h+='<div class="card"><h3 style="font-size:.95rem;margin-bottom:.5rem;">Top VID Expressions</h3>';
    d.top_vids.slice(0,15).forEach(([v,cnt])=>{
      const pct=(cnt/d.total*100).toFixed(1);
      h+=`<div class="bar-row"><span class="bar-label">${esc(v)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.min(pct*3,100)}%;background:var(--tag-vid);"></div></div><span class="bar-count">${cnt}</span></div>`;
    });
    h+='</div>';
  }

  h+='<div class="card"><h3 style="font-size:.95rem;margin-bottom:.5rem;">Browse Samples</h3>';
  h+='<div class="search-bar"><input id="oS" placeholder="Search VID, sentence..." oninput="fO()"/></div>';
  h+='<div id="oSmp"></div><div class="pagination" id="oP"></div></div>';
  c.innerHTML=h;
  fO();
}

function fO(){oPage=0;rOS();}

function rOS(){
  if(!OD||!OD.samples)return;
  const search=(document.getElementById('oS')?.value||'').toLowerCase();
  let f=OD.samples;
  if(search)f=f.filter(s=>(s.vid_expression||'').toLowerCase().includes(search)||(s.sentence||'').toLowerCase().includes(search)||(s.replacement_text||'').toLowerCase().includes(search));
  const total=f.length,start=oPage*OPP,page=f.slice(start,start+OPP);
  const sc=document.getElementById('oSmp');
  if(!page.length){sc.innerHTML='<div class="empty">No matching samples.</div>';document.getElementById('oP').innerHTML='';return;}
  let h='<table><thead><tr><th>ID</th><th>VID</th><th>Replacement</th><th>Sentence</th></tr></thead><tbody>';
  page.forEach(s=>{
    const short=(s.sentence||'').slice(0,90)+((s.sentence||'').length>90?'…':'');
    h+=`<tr><td>${esc(s.sample_id||'')}</td><td><span class="mwe-tag VID">${esc(s.vid_expression||'')}</span></td><td><span class="replacement">${esc(s.replacement_text||'')}</span></td><td style="font-size:.8rem;">${esc(short)}</td></tr>`;
  });
  h+='</tbody></table>';
  sc.innerHTML=h;
  const pc=document.getElementById('oP'),pages=Math.ceil(total/OPP);
  let ph='';
  if(oPage>0)ph+=`<button class="btn-ghost" onclick="oPage--;rOS();">◀ Prev</button>`;
  ph+=`<span style="font-size:.8rem;color:var(--text-dim);padding:.3rem .5rem;">${start+1}–${Math.min(start+OPP,total)} of ${total}</span>`;
  if(oPage<pages-1)ph+=`<button class="btn-ghost" onclick="oPage++;rOS();">Next ▶</button>`;
  pc.innerHTML=ph;
}
</script>
</body>
</html>
"""

# ─── Annotation Template ─────────────────────────────────────────────────

ANNOTATION_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Annotation — VID Simplification</title>
<style>
:root {
  --bg: #0f1117; --surface: #1a1d27; --surface2: #242836; --border: #2e3348;
  --accent: #6c5ce7; --accent-light: #a29bfe;
  --green: #00cec9; --green-bg: rgba(0,206,201,.08);
  --yellow: #fdcb6e; --yellow-bg: rgba(253,203,110,.10);
  --highlight: #e0a3ff; --highlight-bg: rgba(224,163,255,.18);
  --text: #e4e6f0; --text-dim: #8b8fa3;
  --radius: 12px; --shadow: 0 4px 24px rgba(0,0,0,.35);
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body { background: var(--bg); color: var(--text); font-family: 'Inter', 'Segoe UI', sans-serif; min-height: 100vh; }
.container { max-width: 820px; margin: 0 auto; padding: 2rem 1.5rem; }
h1 { font-size: 1.6rem; font-weight: 700; margin-bottom: .3rem; }
h1 span { color: var(--accent-light); }
.subtitle { color: var(--text-dim); font-size: .85rem; margin-bottom: 1.5rem; }

/* Login */
#login-section { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 2rem; margin-top: 2rem; }
#login-section label { display: block; font-weight: 600; margin-bottom: .5rem; font-size: .95rem; }
#login-section input { width: 100%; padding: .7rem 1rem; border: 1px solid var(--border); border-radius: 8px; background: var(--surface2); color: var(--text); font-size: 1rem; outline: none; }
#login-section input:focus { border-color: var(--accent); }
.btn { display: inline-block; padding: .65rem 1.5rem; border: none; border-radius: 8px; font-size: .9rem; font-weight: 600; cursor: pointer; transition: .15s; }
.btn-primary { background: var(--accent); color: #fff; margin-top: 1rem; }
.btn-primary:hover { background: var(--accent-light); }
.btn-primary:disabled { opacity: .4; cursor: not-allowed; }

/* Progress bar */
.progress-bar-wrap { background: var(--surface2); border-radius: 8px; height: 10px; margin: 1rem 0; overflow: hidden; }
.progress-bar-fill { height: 100%; background: var(--green); border-radius: 8px; transition: width .3s; }
.progress-text { color: var(--text-dim); font-size: .82rem; margin-bottom: .5rem; }

/* Sample card */
.sample-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.5rem; margin-bottom: 1.2rem; }
.sample-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }
.sample-id { font-size: .8rem; color: var(--text-dim); font-family: monospace; }

.section-label { font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--text-dim); font-weight: 600; margin-bottom: .4rem; }

.variants-list { display: flex; flex-direction: column; gap: .6rem; margin-bottom: 1rem; }
.variant-option { position: relative; display: flex; align-items: flex-start; gap: .8rem; background: var(--surface2); border: 2px solid transparent; border-radius: 10px; padding: .9rem 1rem; cursor: pointer; transition: .15s; }
.variant-option:hover { border-color: var(--accent); }
.variant-option.selected { border-color: var(--green); background: var(--green-bg); }
.variant-option.saved { border-color: var(--yellow); background: var(--yellow-bg); opacity: .85; }
.variant-radio { margin-top: .25rem; accent-color: var(--green); width: 18px; height: 18px; cursor: pointer; flex-shrink: 0; }
.variant-body { flex: 1; }
.variant-label { font-size: .78rem; color: var(--accent-light); font-weight: 700; text-transform: uppercase; letter-spacing: .04em; margin-bottom: .25rem; }
.variant-text { font-size: .92rem; line-height: 1.5; }
.variant-text .hl { background: var(--highlight-bg); color: var(--highlight); padding: .1rem .3rem; border-radius: 4px; font-weight: 600; }

.nav-buttons { display: flex; gap: .8rem; justify-content: space-between; align-items: center; margin-top: 1.2rem; }
.btn-ghost { background: transparent; border: 1px solid var(--border); color: var(--text); padding: .5rem 1.2rem; border-radius: 8px; cursor: pointer; font-size: .85rem; transition: .15s; }
.btn-ghost:hover { border-color: var(--accent); color: var(--accent-light); }
.btn-save { background: var(--green); color: #0f1117; font-weight: 700; }
.btn-save:hover { opacity: .85; }
.btn-save:disabled { opacity: .4; cursor: not-allowed; }

.done-msg { text-align: center; padding: 3rem 1rem; }
.done-msg h2 { color: var(--green); margin-bottom: .5rem; }

.skip-controls { display: flex; gap: .5rem; align-items: center; margin-bottom: 1rem; }
.skip-controls label { font-size: .82rem; color: var(--text-dim); }
.skip-controls input[type=checkbox] { accent-color: var(--accent); }

.instruction-box { background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; padding: .7rem 1rem; margin-bottom: 1.2rem; font-size: .84rem; color: var(--text-dim); line-height: 1.45; }
</style>
</head>
<body>
<div class="container">
  <h1>Annotation — <span>VID Simplification</span></h1>
  <p class="subtitle">Alege varianta care sună mai natural în limba română.</p>

  <!-- Login -->
  <div id="login-section">
    <label for="username-input">Numele tău / ID adnotator</label>
    <input id="username-input" type="text" placeholder="ex. maria_popescu" autocomplete="off"/>
    <button class="btn btn-primary" id="start-btn" onclick="startAnnotation()">Start</button>
  </div>

  <!-- Annotation workspace (hidden until login) -->
  <div id="annotation-workspace" style="display:none;">
    <div class="progress-text" id="progress-text"></div>
    <div class="progress-bar-wrap"><div class="progress-bar-fill" id="progress-fill"></div></div>

    <div class="skip-controls">
      <input type="checkbox" id="skip-done" checked onchange="renderCurrent()"/>
      <label for="skip-done">Sari peste cele deja adnotate</label>
    </div>

    <div class="instruction-box">
      Ai mai jos mai multe variante ale aceleiași propoziții. Partea diferită este <span style="color:var(--highlight);font-weight:600;">evidențiată</span>.
      Alege varianta care ți se pare mai naturală și mai ușor de înțeles.
    </div>

    <div id="sample-container"></div>

    <div class="nav-buttons">
      <button class="btn btn-ghost" id="prev-btn" onclick="navigate(-1)">&#9664; Înapoi</button>
      <span id="page-indicator" style="font-size:.82rem;color:var(--text-dim);"></span>
      <button class="btn btn-ghost" id="next-btn" onclick="navigate(1)">Înainte &#9654;</button>
    </div>
  </div>
</div>

<script>
let SAMPLES=[], ANNOTATED={}, USERNAME='', IDX=0;

function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}

function highlightIn(sentenceHtml, phrase){
  if(!phrase) return sentenceHtml;
  const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  const re = new RegExp('('+escaped+')','gi');
  return sentenceHtml.replace(re, '<span class="hl">$1</span>');
}

function startAnnotation(){
  const u=document.getElementById('username-input').value.trim();
  if(!u){alert('Introdu numele tău.');return;}
  USERNAME=u;
  document.getElementById('login-section').style.display='none';
  document.getElementById('annotation-workspace').style.display='block';
  loadSamples();
}

function shuffleArray(arr){
  for(let i=arr.length-1;i>0;i--){
    const j=Math.floor(Math.random()*(i+1));
    [arr[i],arr[j]]=[arr[j],arr[i]];
  }
  return arr;
}

async function loadSamples(){
  const [samplesRes, progressRes] = await Promise.all([
    fetch('/api/annotate/samples'),
    fetch('/api/annotate/progress?username='+encodeURIComponent(USERNAME))
  ]);
  const samplesData = await samplesRes.json();
  const progressData = await progressRes.json();
  SAMPLES = samplesData.samples || [];
  ANNOTATED = progressData.annotated || {};
  // Build shuffled display options for each sample
  const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  SAMPLES.forEach(s => {
    // Each option: {id, sentence_html, highlight_phrase, is_original, variant_idx}
    const opts = [];
    opts.push({id:'original', sentenceHtml: highlightIn(esc(s.original_sentence), s.vid_expression), is_original:true, variant_idx:-1});
    (s.variants||[]).forEach((v,i) => {
      opts.push({id:'variant_'+i, sentenceHtml: highlightIn(esc(v.simplified_sentence), v.replacement_text), is_original:false, variant_idx:i});
    });
    shuffleArray(opts);
    opts.forEach((o,i) => { o.label = 'Varianta ' + LETTERS[i]; o.displayKey = 'opt_'+i; });
    s._options = opts;
  });
  IDX = 0;
  if(document.getElementById('skip-done').checked){
    const first = SAMPLES.findIndex(s => !ANNOTATED[s.sample_id]);
    if(first >= 0) IDX = first;
  }
  renderCurrent();
}

function getVisibleIndices(){
  const skip = document.getElementById('skip-done').checked;
  let indices = [];
  for(let i=0;i<SAMPLES.length;i++){
    if(!skip || !ANNOTATED[SAMPLES[i].sample_id]) indices.push(i);
  }
  return indices;
}

function renderCurrent(){
  if(!SAMPLES.length){
    document.getElementById('sample-container').innerHTML='<div class="done-msg"><h2>Nu s-au încărcat date.</h2></div>';
    return;
  }
  const totalAnnotated = Object.keys(ANNOTATED).length;
  const total = SAMPLES.length;
  const pct = Math.round(totalAnnotated/total*100);
  document.getElementById('progress-text').textContent = `Adnotat: ${totalAnnotated} / ${total} (${pct}%)`;
  document.getElementById('progress-fill').style.width = pct+'%';

  const visible = getVisibleIndices();
  if(!visible.length){
    document.getElementById('sample-container').innerHTML='<div class="done-msg"><h2>Gata!</h2><p>Ai adnotat toate exemplele. Mulțumim!</p></div>';
    document.getElementById('page-indicator').textContent='';
    document.getElementById('prev-btn').style.display='none';
    document.getElementById('next-btn').style.display='none';
    return;
  }
  document.getElementById('prev-btn').style.display='';
  document.getElementById('next-btn').style.display='';

  if(IDX<0) IDX=0;
  if(IDX>=SAMPLES.length) IDX=SAMPLES.length-1;
  const skip=document.getElementById('skip-done').checked;
  if(skip && ANNOTATED[SAMPLES[IDX]?.sample_id]){
    const next=visible.find(i=>i>=IDX);
    if(next!==undefined) IDX=next; else IDX=visible[visible.length-1];
  }

  const s=SAMPLES[IDX];
  const existing = ANNOTATED[s.sample_id];
  const posInVisible = visible.indexOf(IDX);
  document.getElementById('page-indicator').textContent = `${posInVisible+1} / ${visible.length}`;

  const opts = s._options || [];

  // Find which display option matches the saved choice
  let savedDisplayKey = null;
  if(existing){
    const savedOpt = opts.find(o => o.id === existing.choice);
    if(savedOpt) savedDisplayKey = savedOpt.displayKey;
  }

  let h = `<div class="sample-card">
    <div class="sample-header">
      <span class="sample-id">#${posInVisible+1}</span>
      <span style="background:var(--highlight-bg);color:var(--highlight);padding:.2rem .6rem;border-radius:6px;font-size:.8rem;font-weight:600;">${esc(s.vid_expression)}</span>
    </div>
    <div class="section-label">Care variantă sună mai natural?</div>
    <div class="variants-list">`;

  opts.forEach(o => {
    const isSaved = savedDisplayKey === o.displayKey;
    h += `<div class="variant-option${isSaved?' saved':''}" onclick="selectVariant(this,'${o.displayKey}')">
      <input type="radio" name="variant" class="variant-radio" value="${o.displayKey}" ${isSaved?'checked':''}/>
      <div class="variant-body">
        <div class="variant-label">${o.label}</div>
        <div class="variant-text">${o.sentenceHtml}</div>
      </div>
    </div>`;
  });

  h += `</div>
    <button class="btn btn-save" id="save-btn" onclick="saveAnnotation()">Salvează &amp; Continuă</button>
    ${existing ? '<span style="font-size:.78rem;color:var(--yellow);margin-left:.8rem;">Deja salvat</span>' : ''}
  </div>`;

  document.getElementById('sample-container').innerHTML = h;
}

function selectVariant(el, value){
  document.querySelectorAll('.variant-option').forEach(o=>o.classList.remove('selected'));
  el.classList.add('selected');
  el.querySelector('input[type=radio]').checked = true;
}

async function saveAnnotation(){
  const checked = document.querySelector('input[name=variant]:checked');
  if(!checked){alert('Alege o variantă.');return;}
  const displayKey = checked.value;
  const s = SAMPLES[IDX];
  const opts = s._options || [];
  const chosen = opts.find(o => o.displayKey === displayKey);
  if(!chosen) return;

  const actualChoice = chosen.id; // 'original' or 'variant_0', 'variant_1', …
  let replacement_text = '';
  let models = [];
  if(!chosen.is_original && chosen.variant_idx >= 0){
    const v = (s.variants||[])[chosen.variant_idx];
    if(v){ replacement_text = v.replacement_text||''; models = v.models||[]; }
  }

  const btn = document.getElementById('save-btn');
  btn.disabled = true;
  btn.textContent = 'Se salvează…';
  const res = await fetch('/api/annotate/save', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({
      username: USERNAME,
      sample_id: s.sample_id,
      choice: actualChoice,
      displayed_as: chosen.label,
      replacement_text: replacement_text,
      models: models,
      vid_expression: s.vid_expression||''
    })
  });
  const data = await res.json();
  if(data.ok){
    ANNOTATED[s.sample_id] = {choice: actualChoice};
    navigate(1);
  } else {
    alert('Eroare: '+(data.error||'necunoscută'));
  }
  btn.disabled = false;
  btn.textContent = 'Salvează & Continuă';
}

function navigate(dir){
  const visible = getVisibleIndices();
  if(!visible.length) { renderCurrent(); return; }
  const cur = visible.indexOf(IDX);
  let next;
  if(cur === -1){
    next = dir > 0 ? visible.find(i=>i>IDX) : [...visible].reverse().find(i=>i<IDX);
    if(next === undefined) next = visible[0];
  } else {
    const ni = cur + dir;
    if(ni < 0) next = visible[0];
    else if(ni >= visible.length) next = visible[visible.length-1];
    else next = visible[ni];
  }
  IDX = next;
  renderCurrent();
  window.scrollTo({top:0, behavior:'smooth'});
}
</script>
</body>
</html>
"""


# ─── Routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, model_name=_llm_name)


@app.route("/api/status")
def api_status():
    return jsonify({
        "robert": _robert is not None,
        "dexonline": _dex is not None,
        "gpt52": _llm_identify is not None,
        "llm_identify": _llm_identify is not None,
        "llm": _llm is not None,
        "llm_name": _llm_name,
    })


@app.route("/api/identify", methods=["POST"])
def api_identify():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    approaches = data.get("approaches", ["robert", "dexonline", "gpt52"])
    if not text:
        return jsonify({"results": []})
    sentences = split_sentences(text)
    results = []
    for sentence in sentences:
        words = tokenize_sentence(sentence)
        if not words:
            continue
        row = {"sentence": sentence}

        # 1. RoBERT
        robert_result = None
        if "robert" in approaches and _robert:
            robert_result = _robert.predict(words)
            row["robert"] = robert_result

        # 2. DexOnline
        dex_result = None
        if "dexonline" in approaches and _dex:
            dex_result = _dex.predict(sentence)
            row["dexonline"] = dex_result

        # 3. LLM + Both Hints (identification)
        if "gpt52" in approaches and _llm_identify:
            r_hint = robert_result if robert_result else {"has_mwe": False, "mwe_spans": []}
            d_hint = dex_result if dex_result else {"has_mwe": False, "detected": ""}
            gpt_result = _llm_identify.predict(sentence, r_hint, d_hint)
            row["gpt52"] = gpt_result

        results.append(row)
    return jsonify({"results": results})


@app.route("/api/simplify", methods=["POST"])
def api_simplify():
    data = request.get_json(force=True)
    sentence = data.get("sentence", "").strip()
    vid_expression = data.get("vid_expression", "").strip()
    vid_lemmas = data.get("vid_lemmas", "")
    if not sentence or not vid_expression or not _llm:
        return jsonify({"error": "Missing sentence/vid_expression or LLM not loaded"})
    try:
        result = _llm.simplify(sentence, vid_expression, vid_lemmas)
        return jsonify(result if result else {"error": "Could not parse LLM response"})
    except Exception as e:
        log.warning(f"Simplification error: {e}")
        return jsonify({"error": str(e)[:200]})


@app.route("/api/golden")
def api_golden():
    entries = load_golden()
    baselines = load_baselines()
    rank1 = [e for e in entries if e.get("variant_rank", 1) == 1]
    unique_ids = set(e["sample_id"] for e in entries)
    avg_overall = sum(e.get("avg_overall", 0) for e in rank1) / len(rank1) if rank1 else 0
    source_dist = dict(Counter(e.get("source_model", "?") for e in rank1))

    samples = [{
        "sample_id": e.get("sample_id", ""),
        "original_sentence": e.get("original_sentence", ""),
        "vid_expression": e.get("vid_expression", ""),
        "vid_lemmas": e.get("vid_lemmas", ""),
        "simplified_sentence": e.get("simplified_sentence", ""),
        "replacement_text": e.get("replacement_text", ""),
        "source_model": e.get("source_model", ""),
        "avg_overall": e.get("avg_overall", 0),
        "variant_rank": e.get("variant_rank", 1),
    } for e in entries]

    return jsonify({
        "total_variants": len(entries),
        "unique_samples": len(unique_ids),
        "avg_overall": avg_overall,
        "source_model_dist": source_dist,
        "baselines": baselines,
        "samples": samples,
    })


@app.route("/annotate")
def annotate_page():
    return render_template_string(ANNOTATION_TEMPLATE)


@app.route("/api/annotate/samples")
def api_annotate_samples():
    entries = load_golden()
    # Group by sample_id, keep only rank-1 entries but collect all_generations
    seen = {}
    for e in entries:
        sid = e.get("sample_id", "")
        rank = e.get("variant_rank", 1)
        if rank != 1:
            continue
        if sid in seen:
            continue
        gens = e.get("all_generations", {})
        repl_map = {}  # replacement_text -> {simp, models}
        for model_name, gen in gens.items():
            simp = gen.get("simplified_sentence", "").strip()
            repl = gen.get("replacement_text", "").strip()
            if repl and simp:
                if repl not in repl_map:
                    repl_map[repl] = {"simplified_sentence": simp, "models": []}
                repl_map[repl]["models"].append(model_name)
        variants = [
            {
                "simplified_sentence": v["simplified_sentence"],
                "replacement_text": repl,
                "models": v["models"],
            }
            for repl, v in repl_map.items()
        ]
        seen[sid] = {
            "sample_id": sid,
            "original_sentence": e.get("original_sentence", ""),
            "vid_expression": e.get("vid_expression", ""),
            "vid_lemmas": e.get("vid_lemmas", ""),
            "variants": variants,
        }
    samples = sorted(seen.values(), key=lambda x: x["sample_id"])
    return jsonify({"total": len(samples), "samples": samples})


@app.route("/api/annotate/save", methods=["POST"])
def api_annotate_save():
    data = request.get_json(force=True)
    username = data.get("username", "").strip()
    sample_id = data.get("sample_id", "").strip()
    choice = data.get("choice", "").strip()  # "original" or "variant_0", "variant_1", …
    displayed_as = data.get("displayed_as", "").strip()  # which shuffled label was shown
    replacement_text = data.get("replacement_text", "").strip()
    models = data.get("models", [])
    vid_expression = data.get("vid_expression", "").strip()
    if not username or not sample_id or not choice:
        return jsonify({"error": "Missing username, sample_id, or choice"}), 400
    # Sanitize username for filesystem safety
    safe_username = re.sub(r'[^\w\-]', '_', username)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = ANNOTATIONS_DIR / f"{safe_username}.json"
    annotations = {}
    if filepath.exists():
        with open(filepath, "r", encoding="utf-8") as f:
            annotations = json.load(f)
    entry = {
        "choice": choice,
        "displayed_as": displayed_as,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vid_expression": vid_expression,
    }
    if choice != "original":
        entry["replacement_text"] = replacement_text
        entry["models"] = models
    annotations[sample_id] = entry
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)
    return jsonify({"ok": True, "total_annotated": len(annotations)})


@app.route("/api/annotate/progress")
def api_annotate_progress():
    username = request.args.get("username", "").strip()
    if not username:
        return jsonify({"annotated": {}})
    safe_username = re.sub(r'[^\w\-]', '_', username)
    filepath = ANNOTATIONS_DIR / f"{safe_username}.json"
    if not filepath.exists():
        return jsonify({"annotated": {}})
    with open(filepath, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    return jsonify({"annotated": annotations})


@app.route("/api/ood")
def api_ood():
    rows = load_ood()
    if not rows:
        return jsonify({"total": 0, "samples": []})
    total = len(rows)
    valid_json = sum(1 for r in rows if str(r.get("valid_json", "")).lower() == "true")
    unique_vids = len(set(r.get("vid_expression", "") for r in rows))
    single_verb = sum(1 for r in rows if r.get("replacement_text") and len(r["replacement_text"].split()) <= 2)
    vid_counts = Counter(r.get("vid_expression", "") for r in rows).most_common(30)

    return jsonify({
        "total": total,
        "unique_vids": unique_vids,
        "valid_json_pct": round(valid_json / total * 100, 1) if total else 0,
        "single_verb_pct": round(single_verb / total * 100, 1) if total else 0,
        "top_vids": vid_counts,
        "samples": [{
            "sample_id": r.get("sample_id", ""),
            "sentence": r.get("sentence", ""),
            "vid_expression": r.get("vid_expression", ""),
            "simplified_sentence": r.get("simplified_sentence", ""),
            "replacement_text": r.get("replacement_text", ""),
        } for r in rows],
    })


# ─── Main ────────────────────────────────────────────────────────────────

def main():
    global _robert, _dex, _llm, _llm_identify, _llm_name

    SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "scripts"

    parser = argparse.ArgumentParser(description="Romanian VID Detection & Simplification UI")
    parser.add_argument("--model_dir", type=str,
                        default=str(PROJECT_ROOT / "outputs" / "monolingual_robert" / "best_model"),
                        help="Path to RoBERT model checkpoint")
    parser.add_argument("--dex_json", type=str,
                        default=str(SCRIPTS_DIR / "Definition.json"),
                        help="Path to DexOnline Definition.json")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-llm-identify", action="store_true",
                        help="Skip LLM identification (only use RoBERT + DexOnline)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip all LLM loading (identification + simplification)")
    parser.add_argument("--annotation-only", action="store_true",
                        help="Lightweight mode: only serve annotation UI (no RoBERT/DexOnline/LLM)")
    parser.add_argument("--no-dexonline", action="store_true", help="Skip DexOnline (no SpaCy needed)")
    parser.add_argument("--model-type", type=str, default="openai",
                        choices=["openai", "huggingface", "gemini", "claude", "local"],
                        help="LLM backend for BOTH identification and simplification (default: openai)")
    parser.add_argument("--model-name", type=str, default="gpt-5.2",
                        help="Model name / deployment for BOTH tasks (default: gpt-5.2)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key for the LLM provider")
    parser.add_argument("--endpoint", type=str, default=None,
                        help="Custom endpoint URL")
    parser.add_argument("--base-url", type=str, default=None,
                        help="Base URL for local provider")
    args = parser.parse_args()

    if args.annotation_only:
        args.no_llm = True
        args.no_dexonline = True
        args.no_llm_identify = True

    # Load heavy ML imports only when needed
    if not args.annotation_only:
        _load_ml_imports()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = None

    # 1. Load RoBERT
    if not args.annotation_only:
        print(f"[RoBERT] Loading from {args.model_dir} (device: {device})")
        _robert = RobertPredictor(args.model_dir, device)
        print("[RoBERT] Ready.\n")
    else:
        print("[RoBERT] Skipped (--annotation-only).\n")

    # 2. Load DexOnline
    if not args.no_dexonline:
        if os.path.exists(args.dex_json):
            try:
                _dex = DexOnlinePredictor(args.dex_json)
                print("[DexOnline] Ready.\n")
            except Exception as e:
                print(f"[DexOnline] Failed to load: {e}\n")
        else:
            print(f"[DexOnline] Definition.json not found at {args.dex_json}, skipping.\n")
    else:
        print("[DexOnline] Skipped (--no-dexonline).\n")

    # 3. Load LLM provider (used for BOTH identification and simplification)
    _llm_name = args.model_name
    if not args.no_llm:
        extra_kwargs = {}
        if args.api_key:
            extra_kwargs["api_key"] = args.api_key
        if args.endpoint:
            extra_kwargs["endpoint"] = args.endpoint
        if args.base_url:
            extra_kwargs["base_url"] = args.base_url
        try:
            _llm = create_provider(model_type=args.model_type, model_name=args.model_name, **extra_kwargs)
            print(f"[LLM] {args.model_type}/{args.model_name} — Ready (identification + simplification).\n")
        except Exception as e:
            print(f"[LLM] Failed to initialize {args.model_type}/{args.model_name}: {e}")
            print("[LLM] Both LLM identification and simplification will be unavailable.\n")
    else:
        print("[LLM] Skipped (--no-llm).\n")

    # 4. Create LLM identification predictor (wraps _llm with hints prompt)
    if not args.no_llm_identify and _llm:
        _llm_identify = LLMIdentificationPredictor(_llm)
        print(f"[LLM Identify] {args.model_name} + RoBERT/DexOnline hints — Ready.\n")
    elif args.no_llm_identify:
        print("[LLM Identify] Skipped (--no-llm-identify).\n")
    else:
        print("[LLM Identify] Unavailable (LLM provider failed to load).\n")

    print(f"Starting UI at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
