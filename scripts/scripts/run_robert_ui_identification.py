#!/usr/bin/env python3
"""
MWE Detection Web UI — Three approaches side-by-side:
  1. RoBERT (fine-tuned transformer)
  2. DexOnline (rule-based dictionary lookup)
  3. GPT-5.2 + Both Hints (LLM adjudicator)

Usage:
    python run_robert_ui.py
    python run_robert_ui.py --port 5001
    python run_robert_ui.py --model_dir path/to/model
    python run_robert_ui.py --no-gpt        # skip GPT if no Azure auth
    python run_robert_ui.py --no-dexonline   # skip DexOnline
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Ensure project root is on sys.path (scripts/scripts -> scripts -> project root)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from flask import Flask, render_template_string, request, jsonify

from src.models.mwe_classifier import MWEClassifier
from src.data.dataset import LABEL_TO_ID, ID_TO_LABEL
from src.data.preprocessing import normalize_romanian_diacritics, clean_text
from src.data.tokenization import align_predictions_to_words
from src.training.evaluate import extract_mwe_spans

# =========================================================================
# Shared text utilities
# =========================================================================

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


# =========================================================================
# 1. RoBERT predictor
# =========================================================================

class RobertPredictor:
    def __init__(self, model_dir: str, device: torch.device):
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
            span_info.append({"type": span["type"], "words": mwe_words})
        return {"has_mwe": len(mwe_spans) > 0, "mwe_spans": span_info}


# =========================================================================
# 2. DexOnline predictor  (V4 logic)
# =========================================================================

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

        # Build lexicon inverted index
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
                words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', lex)
                for w in words:
                    if len(w) >= self._MIN_INDEX_LEN:
                        self.lexicon_inverted[w].add(idx)
                content = frozenset(
                    w for w in words
                    if len(w) >= self._MIN_INDEX_LEN and w not in self._STOPWORDS
                )
                self.lexicon_word_sets.append(content)

        # Build expr inverted index
        self.expr_entries = []
        self.expr_inverted = defaultdict(set)
        self.expr_word_sets = []
        seen_e = set()
        for entry in dex_data["Definition"]:
            rep = entry.get("internalRep", "")
            for match in re.finditer(r'#Expr\.#\s*[$@]([^$@]+)[$@]', rep):
                raw = match.group(1).strip()
                raw = re.sub(r'\.\.\.$', '', raw)
                raw = re.sub(r'\s*\(.*?\)\s*', ' ', raw)
                normed = self._norm(raw)
                if normed and ' ' in normed and normed not in seen_e:
                    seen_e.add(normed)
                    idx = len(self.expr_entries)
                    self.expr_entries.append(normed)
                    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', normed)
                    for w in words:
                        if len(w) >= self._MIN_INDEX_LEN:
                            self.expr_inverted[w].add(idx)
                    content = frozenset(
                        w for w in words
                        if len(w) >= self._MIN_INDEX_LEN and w not in self._STOPWORDS
                    )
                    self.expr_word_sets.append(content)

        # Known reflexive verbs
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

        # Reflexive internalRep index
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
                    words = re.split(r'[\s,;:.!?()\[\]{}"\'/-]+', normed)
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
        """Predict MWE for a single sentence string."""
        text = sentence.translate(self._DIACRITICS)
        doc = self.nlp(text)
        candidates = self._detect_verbal_mwe(doc)
        found, detected = self._match_candidates(candidates)
        return {
            "has_mwe": found,
            "detected": detected if found else "",
        }

    # -- candidate detection --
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

    # -- matching --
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


# =========================================================================
# 3. GPT-5.2 + Both Hints predictor
# =========================================================================

SYSTEM_PROMPT_GPT52 = """\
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
- **IRV**: Inherently Reflexive Verb — removing "se" makes verb ungrammatical or changes meaning. E.g. "a se gândi", "a se naște", "a se ridica".
- **LVC.full**: Light verb + predicative noun. E.g. "a lua o decizie".
- **LVC.cause**: Causative light verb. E.g. "a pune în vânzare".

CRITICAL — IRV vs Passive Reflexive:
- IRV = MWE: removing "se" breaks grammar or changes meaning.
- Passive = NOT MWE: "se" only forms passive voice, verb keeps its meaning.

Output EXACTLY one line:
LABEL: MWE | DETECTED: <the MWE text>
or
LABEL: NON-MWE
"""


class GPT52BothHintsPredictor:
    def __init__(self):
        from openai import AzureOpenAI
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        self.endpoint = "REDACTED"
        self.deployment = "gpt-5.2"
        self.api_version = "2025-01-01-preview"

        credential = DefaultAzureCredential(exclude_shared_token_cache_credential=True)
        token_provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default"
        )
        self.client = AzureOpenAI(
            azure_endpoint=self.endpoint,
            azure_ad_token_provider=token_provider,
            api_version=self.api_version,
        )

    def predict(self, sentence: str, robert_result: dict, dex_result: dict) -> dict:
        """Classify using GPT-5.2 with both DexOnline and RoBERT hints."""
        # Build DexOnline hint
        if dex_result.get("has_mwe"):
            dex_text = f'MWE detected — "{dex_result.get("detected", "")}"'
        else:
            dex_text = "NON-MWE"

        # Build RoBERT hint
        if robert_result.get("has_mwe") and robert_result.get("mwe_spans"):
            spans_str = ", ".join(s["words"] for s in robert_result["mwe_spans"])
            rob_text = f'MWE detected — "{spans_str}"'
        elif robert_result.get("has_mwe"):
            rob_text = "MWE detected (no specific span)"
        else:
            rob_text = "NON-MWE"

        # Agreement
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
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_GPT52},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            reply = response.choices[0].message.content.strip()
            return self._parse_response(reply)
        except Exception as e:
            logging.warning(f"GPT-5.2 API error: {str(e)[:200]}")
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


# =========================================================================
# Flask app + HTML template
# =========================================================================

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MWE Detection — Multi-Approach</title>
<style>
  :root {
    --bg: #0f1117;
    --surface: #1a1d27;
    --surface2: #242836;
    --border: #2e3348;
    --accent: #6c5ce7;
    --accent-light: #a29bfe;
    --green: #00cec9;
    --green-bg: rgba(0,206,201,.08);
    --red: #fd79a8;
    --red-bg: rgba(253,121,168,.08);
    --text: #e4e6f0;
    --text-dim: #8b8fa3;
    --tag-vid: #fd79a8;
    --tag-irv: #6c5ce7;
    --tag-lvc: #00cec9;
    --tag-other: #fdcb6e;
    --robert: #a29bfe;
    --dex: #ffeaa7;
    --gpt: #55efc4;
    --radius: 12px;
    --shadow: 0 4px 24px rgba(0,0,0,.35);
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: 'Segoe UI', Inter, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
    min-height: 100vh; display:flex; flex-direction:column; align-items:center;
  }

  header {
    width:100%; padding:2rem 0 1rem; text-align:center;
    border-bottom:1px solid var(--border);
    background: linear-gradient(180deg,#181b25 0%,var(--bg) 100%);
  }
  header h1 {
    font-size:1.75rem; font-weight:700; letter-spacing:-.02em;
    background:linear-gradient(135deg,var(--accent-light),var(--green));
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  }
  header p { color:var(--text-dim); margin-top:.35rem; font-size:.9rem; }

  main { width:100%; max-width:960px; padding:2rem 1.25rem 4rem; }

  .card {
    background:var(--surface); border:1px solid var(--border);
    border-radius:var(--radius); padding:1.5rem; box-shadow:var(--shadow);
  }
  textarea {
    width:100%; min-height:120px; background:var(--surface2); color:var(--text);
    border:1px solid var(--border); border-radius:8px;
    padding:.85rem 1rem; font-size:.95rem; line-height:1.6;
    resize:vertical; transition:border-color .2s; font-family:inherit;
  }
  textarea:focus { outline:none; border-color:var(--accent); }
  textarea::placeholder { color:var(--text-dim); }

  .actions { display:flex; justify-content:flex-end; align-items:center; gap:.75rem; margin-top:1rem; }
  button {
    font-family:inherit; cursor:pointer; border:none; border-radius:8px;
    font-size:.9rem; font-weight:600; padding:.65rem 1.5rem; transition:all .2s;
  }
  .btn-primary { background:var(--accent); color:#fff; }
  .btn-primary:hover { background:#5b4bd5; }
  .btn-primary:disabled { opacity:.5; cursor:wait; }
  .btn-ghost { background:transparent; color:var(--text-dim); border:1px solid var(--border); }
  .btn-ghost:hover { border-color:var(--text-dim); color:var(--text); }

  /* ---- Approach selector ---- */
  .approach-bar {
    display:flex; gap:.5rem; margin-top:1.5rem; flex-wrap:wrap;
  }
  .approach-toggle {
    padding:.4rem .9rem; border-radius:20px; font-size:.8rem; font-weight:600;
    border:1px solid var(--border); background:var(--surface2); color:var(--text-dim);
    cursor:pointer; transition:all .2s; user-select:none;
  }
  .approach-toggle.active { border-color:var(--accent); color:var(--text); background:rgba(108,92,231,.15); }
  .approach-toggle.disabled { opacity:.35; cursor:not-allowed; }
  .approach-toggle .dot {
    display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.4rem;
  }
  .dot-robert { background:var(--robert); }
  .dot-dex    { background:var(--dex); }
  .dot-gpt    { background:var(--gpt); }

  /* ---- Results ---- */
  #results { margin-top:1.75rem; }
  .result-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem; }
  .result-header h2 { font-size:1.1rem; font-weight:600; }
  .result-stats {
    font-size:.82rem; color:var(--text-dim); background:var(--surface2);
    padding:.3rem .75rem; border-radius:20px;
  }

  .sentence-card {
    background:var(--surface); border:1px solid var(--border);
    border-radius:var(--radius); padding:1.15rem 1.25rem;
    margin-bottom:.85rem; transition:border-color .2s;
  }
  .sentence-card:hover { border-color:var(--accent); }

  .sentence-meta { display:flex; align-items:center; gap:.6rem; margin-bottom:.6rem; }
  .sentence-idx {
    font-size:.75rem; font-weight:700; color:var(--text-dim);
    background:var(--surface2); padding:.15rem .5rem; border-radius:4px;
  }
  .sentence-text { font-size:.93rem; line-height:1.65; color:var(--text); word-break:break-word; }

  /* ---- Per-approach result rows ---- */
  .approach-results { margin-top:.75rem; display:flex; flex-direction:column; gap:.5rem; }
  .approach-row {
    display:flex; align-items:flex-start; gap:.65rem;
    padding:.55rem .75rem; border-radius:8px; background:var(--surface2);
  }
  .approach-label {
    flex-shrink:0; font-size:.72rem; font-weight:800; text-transform:uppercase;
    letter-spacing:.04em; padding:.2rem .5rem; border-radius:4px;
    min-width:72px; text-align:center;
  }
  .approach-label.robert { background:rgba(162,155,254,.15); color:var(--robert); }
  .approach-label.dex    { background:rgba(255,234,167,.12); color:var(--dex); }
  .approach-label.gpt    { background:rgba(85,239,196,.12);  color:var(--gpt); }

  .approach-verdict {
    font-size:.84rem; color:var(--text); display:flex; flex-wrap:wrap;
    align-items:center; gap:.4rem;
  }
  .verdict-badge {
    font-size:.7rem; font-weight:700; text-transform:uppercase;
    padding:.12rem .45rem; border-radius:4px; letter-spacing:.03em;
  }
  .verdict-badge.mwe  { background:var(--green-bg); color:var(--green); }
  .verdict-badge.none  { background:var(--surface); color:var(--text-dim); border:1px solid var(--border); }
  .verdict-badge.error { background:var(--red-bg); color:var(--red); }

  .mwe-tag {
    display:inline-flex; align-items:center; gap:.3rem;
    font-size:.78rem; padding:.2rem .55rem; border-radius:5px; font-weight:600;
  }
  .mwe-tag .type { font-size:.65rem; font-weight:800; text-transform:uppercase; opacity:.85; }
  .mwe-tag.VID        { background:rgba(253,121,168,.12); color:var(--tag-vid); }
  .mwe-tag.IRV        { background:rgba(108,92,231,.12);  color:var(--tag-irv); }
  .mwe-tag.LVC        { background:rgba(0,206,201,.12);   color:var(--tag-lvc); }
  .mwe-tag.detected   { background:rgba(255,255,255,.06); color:var(--text); border:1px solid var(--border); }

  .spinner { display:none; width:18px; height:18px;
    border:2px solid var(--border); border-top-color:var(--accent-light);
    border-radius:50%; animation:spin .6s linear infinite;
  }
  @keyframes spin { to { transform:rotate(360deg); } }

  .empty-state { text-align:center; color:var(--text-dim); padding:3rem 1rem; font-size:.95rem; }
  .empty-state span { font-size:2rem; display:block; margin-bottom:.75rem; }

  .status-bar {
    margin-top:1rem; font-size:.8rem; color:var(--text-dim);
    display:flex; gap:1.2rem; flex-wrap:wrap;
  }
  .status-item { display:flex; align-items:center; gap:.35rem; }
  .status-dot { width:6px; height:6px; border-radius:50%; }
  .status-dot.on  { background:var(--green); }
  .status-dot.off { background:var(--red); }

  ::-webkit-scrollbar { width:6px; }
  ::-webkit-scrollbar-track { background:var(--bg); }
  ::-webkit-scrollbar-thumb { background:var(--border); border-radius:3px; }
</style>
</head>
<body>

<header>
  <h1>Romanian MWE Detection</h1>
  <p>Compare RoBERT, DexOnline &amp; GPT-5.2 side by side</p>
</header>

<main>
  <div class="card">
    <textarea id="inputText" placeholder="Paste Romanian text here… e.g. Maria se uită la televizor și nu ia în seamă pe nimeni."></textarea>
    <div class="actions">
      <div class="spinner" id="spinner"></div>
      <button class="btn-ghost" onclick="clearAll()">Clear</button>
      <button class="btn-primary" id="analyzeBtn" onclick="analyze()">Analyze</button>
    </div>

    <div class="approach-bar">
      <div class="approach-toggle active" data-approach="robert" onclick="toggleApproach(this)">
        <span class="dot dot-robert"></span>RoBERT
      </div>
      <div class="approach-toggle active" id="togDex" data-approach="dexonline" onclick="toggleApproach(this)">
        <span class="dot dot-dex"></span>DexOnline
      </div>
      <div class="approach-toggle active" id="togGpt" data-approach="gpt52" onclick="toggleApproach(this)">
        <span class="dot dot-gpt"></span>GPT-5.2 + Both Hints
      </div>
    </div>

    <div class="status-bar" id="statusBar"></div>
  </div>

  <div id="results"></div>
</main>

<script>
const STATE = { robert: true, dexonline: true, gpt52: true };
let AVAILABLE = { robert: true, dexonline: true, gpt52: true };

function initStatus(avail) {
  AVAILABLE = avail;
  const bar = document.getElementById('statusBar');
  bar.innerHTML = [
    statusItem('RoBERT', avail.robert, 'robert'),
    statusItem('DexOnline', avail.dexonline, 'dex'),
    statusItem('GPT-5.2', avail.gpt52, 'gpt'),
  ].join('');
  if (!avail.dexonline) { document.getElementById('togDex').classList.add('disabled'); STATE.dexonline = false; document.getElementById('togDex').classList.remove('active'); }
  if (!avail.gpt52) { document.getElementById('togGpt').classList.add('disabled'); STATE.gpt52 = false; document.getElementById('togGpt').classList.remove('active'); }
}

function statusItem(name, on, cls) {
  return `<div class="status-item"><span class="status-dot ${on?'on':'off'}"></span>${name} ${on?'ready':'unavailable'}</div>`;
}

function toggleApproach(el) {
  const a = el.dataset.approach;
  if (!AVAILABLE[a]) return;
  STATE[a] = !STATE[a];
  el.classList.toggle('active', STATE[a]);
}

async function analyze() {
  const text = document.getElementById('inputText').value.trim();
  if (!text) return;
  const approaches = Object.keys(STATE).filter(k => STATE[k] && AVAILABLE[k]);
  if (approaches.length === 0) { alert('Select at least one approach.'); return; }

  const btn = document.getElementById('analyzeBtn');
  const spinner = document.getElementById('spinner');
  btn.disabled = true;
  spinner.style.display = 'block';
  document.getElementById('results').innerHTML = '';

  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text, approaches })
    });
    const data = await resp.json();
    renderResults(data.results, approaches);
  } catch (e) {
    document.getElementById('results').innerHTML =
      '<div class="empty-state"><span>⚠️</span>Error contacting server.</div>';
  } finally {
    btn.disabled = false;
    spinner.style.display = 'none';
  }
}

function renderResults(results, approaches) {
  const container = document.getElementById('results');
  if (!results || results.length === 0) {
    container.innerHTML = '<div class="empty-state"><span>🔍</span>No sentences found.</div>';
    return;
  }

  // Count MWEs per approach
  const stats = {};
  approaches.forEach(a => { stats[a] = results.filter(r => r[a] && r[a].has_mwe).length; });
  const statsStr = approaches.map(a => {
    const labels = {robert:'RoBERT', dexonline:'DexOnline', gpt52:'GPT-5.2'};
    return `${labels[a]}: ${stats[a]}`;
  }).join(' · ');

  let html = `<div class="result-header">
    <h2>Results</h2>
    <span class="result-stats">${results.length} sentences · ${statsStr}</span>
  </div>`;

  results.forEach(r => {
    const anyMwe = approaches.some(a => r[a] && r[a].has_mwe);

    html += `<div class="sentence-card">
      <div class="sentence-meta">
        <span class="sentence-idx">#${r.sentence_index + 1}</span>
      </div>
      <div class="sentence-text">${escapeHtml(r.sentence)}</div>
      <div class="approach-results">`;

    approaches.forEach(a => {
      const res = r[a];
      const labelCls = a === 'gpt52' ? 'gpt' : (a === 'dexonline' ? 'dex' : 'robert');
      const labelName = a === 'gpt52' ? 'GPT-5.2' : (a === 'dexonline' ? 'DexOnline' : 'RoBERT');

      html += `<div class="approach-row">
        <span class="approach-label ${labelCls}">${labelName}</span>
        <div class="approach-verdict">`;

      if (!res) {
        html += `<span class="verdict-badge error">N/A</span>`;
      } else if (res.error) {
        html += `<span class="verdict-badge error">Error</span><span style="font-size:.78rem;color:var(--text-dim)">${escapeHtml(res.error)}</span>`;
      } else if (res.has_mwe) {
        html += `<span class="verdict-badge mwe">MWE</span>`;
        // RoBERT has typed spans
        if (res.mwe_spans && res.mwe_spans.length > 0) {
          res.mwe_spans.forEach(s => {
            const tc = ['VID','IRV'].includes(s.type) ? s.type : (s.type.startsWith('LVC') ? 'LVC' : 'detected');
            html += `<span class="mwe-tag ${tc}"><span class="type">${s.type}</span>${escapeHtml(s.words)}</span>`;
          });
        }
        // DexOnline / GPT have a detected string
        if (res.detected) {
          html += `<span class="mwe-tag detected">${escapeHtml(res.detected)}</span>`;
        }
      } else {
        html += `<span class="verdict-badge none">No MWE</span>`;
      }

      html += `</div></div>`;
    });

    html += `</div></div>`;
  });

  container.innerHTML = html;
}

function clearAll() {
  document.getElementById('inputText').value = '';
  document.getElementById('results').innerHTML = '';
}

function escapeHtml(t) {
  const d = document.createElement('div');
  d.textContent = t;
  return d.innerHTML;
}

document.getElementById('inputText').addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') analyze();
});

// Load status on page load
fetch('/status').then(r=>r.json()).then(d=>initStatus(d));
</script>
</body>
</html>
"""

app = Flask(__name__)

# Globals
_robert: Optional[RobertPredictor] = None
_dex: Optional[DexOnlinePredictor] = None
_gpt: Optional[GPT52BothHintsPredictor] = None


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/status")
def status():
    return jsonify({
        "robert": _robert is not None,
        "dexonline": _dex is not None,
        "gpt52": _gpt is not None,
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    approaches = data.get("approaches", ["robert"])
    if not text:
        return jsonify({"results": []})

    sentences = split_sentences(text)
    results = []
    for idx, sentence in enumerate(sentences):
        words = tokenize_sentence(sentence)
        if not words:
            continue
        row = {"sentence_index": idx, "sentence": sentence}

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

        # 3. GPT-5.2 + Both Hints (needs RoBERT + DexOnline results)
        if "gpt52" in approaches and _gpt:
            r_hint = robert_result if robert_result else {"has_mwe": False, "mwe_spans": []}
            d_hint = dex_result if dex_result else {"has_mwe": False, "detected": ""}
            gpt_result = _gpt.predict(sentence, r_hint, d_hint)
            row["gpt52"] = gpt_result

        results.append(row)

    return jsonify({"results": results})


def main():
    global _robert, _dex, _gpt

    parser = argparse.ArgumentParser(description="MWE Detection Web UI — Multi-Approach")
    parser.add_argument(
        "--model_dir", type=str,
        default=str(PROJECT_ROOT / "outputs" / "monolingual_robert" / "best_model"),
        help="Path to RoBERT model checkpoint directory",
    )
    parser.add_argument(
        "--dex_json", type=str,
        default=str(SCRIPT_DIR / "Definition.json"),
        help="Path to DexOnline Definition.json",
    )
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-gpt", action="store_true", help="Skip GPT-5.2 (no Azure auth needed)")
    parser.add_argument("--no-dexonline", action="store_true", help="Skip DexOnline (no SpaCy needed)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load RoBERT
    print(f"[RoBERT] Loading from {args.model_dir} (device: {device})")
    _robert = RobertPredictor(args.model_dir, device)
    print("[RoBERT] Ready.\n")

    # Load DexOnline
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

    # Load GPT-5.2
    if not args.no_gpt:
        try:
            _gpt = GPT52BothHintsPredictor()
            print("[GPT-5.2] Ready.\n")
        except Exception as e:
            print(f"[GPT-5.2] Failed to initialize: {e}\n")
    else:
        print("[GPT-5.2] Skipped (--no-gpt).\n")

    print(f"Starting UI at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
