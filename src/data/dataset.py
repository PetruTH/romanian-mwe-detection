"""
Dataset classes for PARSEME Shared Task data (.cupt format).

Supports loading data from PARSEME editions 1.1, 1.2, and 2.0, with
automatic deduplication when combining multiple editions.

Handles:
- Parsing .cupt files (CoNLL-U Plus format with PARSEME:MWE annotations)
- Converting PARSEME MWE annotations to BIO tagging format
- Creating PyTorch datasets for monolingual and multilingual training
- Combining data from multiple PARSEME editions with deduplication
- Collecting training MWE vocabulary for unseen MWE evaluation

Romanian MWE types: VID, LVC.full, LVC.cause, IRV

Reference datasets:
    - PARSEME 1.1 (2018): https://gitlab.com/parseme/sharedtask-data (edition 1.1)
    - PARSEME 1.2 (2020): https://gitlab.com/parseme/sharedtask-data (edition 1.2)
    - PARSEME 2.0 (2024): https://gitlab.com/parseme/sharedtask-data (edition 2.0)
"""

import os
import logging
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import AutoTokenizer

from src.data.preprocessing import preprocess_token
from src.data.tokenization import tokenize_and_align_labels

logger = logging.getLogger(__name__)

# ============================================================================
# Label scheme
# ============================================================================

# All MWE types across PARSEME 1.1, 1.2, and 2.0
# (universal + quasi-universal + language-specific)
MWE_TYPES = [
    "VID",        # Verbal idiom (universal)
    "LVC.full",   # Light verb construction - full (universal)
    "LVC.cause",  # Light verb construction - causative (universal)
    "IRV",        # Inherently reflexive verb (universal)
    "VPC.full",   # Verb-particle construction - full (quasi-universal)
    "VPC.semi",   # Verb-particle construction - semi (quasi-universal)
    "MVC",        # Multi-verb construction (language-specific)
    "IAV",        # Inherently adpositional verb (language-specific)
    "LS.ICV",     # German inherently clitic verb (language-specific)
]

# BIO label list: O + B-/I- for each MWE type
LABEL_LIST = ["O"]
for _mwe_type in MWE_TYPES:
    LABEL_LIST.append(f"B-{_mwe_type}")
    LABEL_LIST.append(f"I-{_mwe_type}")

LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

# ============================================================================
# Language codes
# ============================================================================

# Union of all languages across PARSEME 1.1, 1.2, and 2.0
LANGUAGE_CODES = [
    "AR",  # Arabic (2.0)
    "BG",  # Bulgarian (1.1)
    "CS",  # Czech (2.0)
    "DE",  # German (1.1, 1.2, 2.0)
    "EL",  # Modern Greek (1.1, 1.2, 2.0)
    "EN",  # English (1.1)
    "ES",  # Spanish (1.1)
    "EU",  # Basque (1.1, 1.2, 2.0)
    "FA",  # Farsi/Persian (1.1, 2.0)
    "FR",  # French (1.1, 1.2, 2.0)
    "GA",  # Irish (1.2, 2.0)
    "HE",  # Hebrew (1.1, 1.2, 2.0)
    "HI",  # Hindi (1.1, 1.2, 2.0)
    "HR",  # Croatian (1.1)
    "HU",  # Hungarian (1.1)
    "IT",  # Italian (1.1, 1.2, 2.0)
    "LT",  # Lithuanian (1.1)
    "PL",  # Polish (1.1, 1.2, 2.0)
    "PT",  # Portuguese (1.1, 1.2, 2.0)
    "RO",  # Romanian (1.1, 1.2, 2.0)
    "SL",  # Slovenian (1.1)
    "SV",  # Swedish (1.2, 2.0)
    "TR",  # Turkish (1.1, 1.2, 2.0)
    "ZH",  # Chinese (1.2, 2.0)
]

LANGUAGE_TO_ID = {lang: i for i, lang in enumerate(LANGUAGE_CODES)}


# ============================================================================
# CUPT file parsing
# ============================================================================


def parse_cupt_file(
    filepath: str,
    normalize_diacritics: bool = False,
) -> List[Dict]:
    """
    Parse a PARSEME .cupt file and extract sentences with MWE annotations.

    The .cupt format is CoNLL-U Plus with an additional PARSEME:MWE column:
    - Column 0: ID (token index, 1-based)
    - Column 1: FORM (word form)
    - Column 2: LEMMA
    - Columns 3-9: UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC
    - Column 10: PARSEME:MWE annotation

    MWE annotations:
    - '*' = not part of any MWE
    - 'N:TYPE' = first token of MWE #N of type TYPE (e.g., '1:VID')
    - 'N' = continuation token of MWE #N
    - 'N:TYPE;M:TYPE2' = overlapping MWEs

    Args:
        filepath: Path to the .cupt file.
        normalize_diacritics: Whether to normalize Romanian diacritics.

    Returns:
        List of sentence dictionaries with:
        - 'words': list of word tokens
        - 'lemmas': list of lemmas
        - 'labels': list of BIO labels
        - 'mwe_spans': list of MWE span dicts for evaluation
    """
    sentences = []
    current_words = []
    current_lemmas = []
    current_mwe_col = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            # Empty line = sentence boundary
            if line == "":
                if current_words:
                    labels, mwe_spans = _convert_mwe_to_bio(
                        current_words, current_lemmas, current_mwe_col
                    )
                    sentences.append(
                        {
                            "words": current_words,
                            "lemmas": current_lemmas,
                            "labels": labels,
                            "mwe_spans": mwe_spans,
                        }
                    )
                    current_words = []
                    current_lemmas = []
                    current_mwe_col = []
                continue

            # Skip comment lines
            if line.startswith("#"):
                continue

            fields = line.split("\t")
            if len(fields) < 11:
                continue

            token_id = fields[0]

            # Skip multi-word token lines (e.g., "3-4") and empty nodes (e.g., "1.1")
            if "-" in token_id or "." in token_id:
                continue

            word = fields[1]
            lemma = fields[2] if fields[2] != "_" else word.lower()

            if normalize_diacritics:
                word = preprocess_token(word, normalize_diacritics=True)
                lemma = preprocess_token(lemma, normalize_diacritics=True)

            mwe_annotation = fields[10] if len(fields) > 10 else "*"

            current_words.append(word)
            current_lemmas.append(lemma)
            current_mwe_col.append(mwe_annotation)

    # Handle last sentence if file doesn't end with empty line
    if current_words:
        labels, mwe_spans = _convert_mwe_to_bio(
            current_words, current_lemmas, current_mwe_col
        )
        sentences.append(
            {
                "words": current_words,
                "lemmas": current_lemmas,
                "labels": labels,
                "mwe_spans": mwe_spans,
            }
        )

    return sentences


def _convert_mwe_to_bio(
    words: List[str],
    lemmas: List[str],
    mwe_annotations: List[str],
) -> Tuple[List[str], List[Dict]]:
    """
    Convert PARSEME MWE annotations to BIO labels.

    Handles:
    - Simple annotations: '1:VID', '1'
    - Overlapping annotations: '1:VID;2:LVC.full'
    - Discontinuous MWEs (tokens of same MWE separated by non-MWE tokens)

    For overlapping MWEs at the same position, the first annotation takes
    priority for the BIO label (standard single-label sequence tagging).

    Args:
        words: List of word tokens.
        lemmas: List of lemma tokens.
        mwe_annotations: List of PARSEME MWE annotation strings.

    Returns:
        Tuple of:
        - BIO labels list (one per token)
        - MWE spans list (for evaluation), each with 'type', 'positions', 'words', 'lemmas'
    """
    labels = ["O"] * len(words)
    active_mwes = {}  # mwe_id -> mwe_type
    mwe_positions = defaultdict(list)  # mwe_id -> list of positions

    for i, annotation in enumerate(mwe_annotations):
        if annotation == "*" or annotation == "_" or annotation == "":
            continue

        # Handle multiple annotations separated by ';'
        parts = annotation.split(";")
        first_label_set = False

        for part in parts:
            part = part.strip()
            if not part:
                continue

            if ":" in part:
                # Beginning of a new MWE: "N:TYPE"
                mwe_id, mwe_type = part.split(":", 1)
                active_mwes[mwe_id] = mwe_type
                mwe_positions[mwe_id].append(i)

                if not first_label_set and mwe_type in MWE_TYPES:
                    labels[i] = f"B-{mwe_type}"
                    first_label_set = True
            else:
                # Continuation of an existing MWE: just "N"
                mwe_id = part
                if mwe_id in active_mwes:
                    mwe_type = active_mwes[mwe_id]
                    mwe_positions[mwe_id].append(i)

                    if not first_label_set and mwe_type in MWE_TYPES:
                        labels[i] = f"I-{mwe_type}"
                        first_label_set = True

    # Build MWE spans for evaluation
    mwe_spans = []
    for mwe_id, positions in mwe_positions.items():
        if mwe_id in active_mwes:
            mwe_type = active_mwes[mwe_id]
            mwe_spans.append(
                {
                    "type": mwe_type,
                    "positions": tuple(positions),
                    "words": tuple(words[p] for p in positions),
                    "lemmas": tuple(lemmas[p] for p in positions),
                }
            )

    return labels, mwe_spans


def collect_training_mwes(sentences: List[Dict]) -> Set[tuple]:
    """
    Collect all MWE canonical forms from training data for unseen MWE evaluation.

    Following the official PARSEME evaluation methodology:
    - Canonical form = sorted multiset of LEMMA values (case-sensitive)
    - MWE type is NOT included (consistent with PARSEME SeenInfo._seen_in_train)
    - Uses sorted tuple to represent the multiset (equivalent to FrozenCounter)

    An MWE in the test set is considered "unseen" if its lemma multiset was
    not seen in training.

    Args:
        sentences: List of parsed sentence dictionaries.

    Returns:
        Set of canonical MWE tuples (sorted lemma multisets).
    """
    mwe_set = set()
    for sent in sentences:
        for span in sent["mwe_spans"]:
            # PARSEME standard: sorted multiset of lemmas, no type, case-sensitive
            canonical = tuple(sorted(span["lemmas"]))
            mwe_set.add(canonical)
    return mwe_set


# ============================================================================
# Multi-version loading
# ============================================================================

# PARSEME editions have different directory layouts:
#   1.1: {root}/1.1/{LANG}/train.cupt
#   1.2: {root}/1.2/{LANG}/train.cupt
#   2.0: {root}/2.0/subtask1/{LANG}/train.cupt  (test is test.blind.cupt)
VERSION_SUBDIR = {
    "1.1": "",
    "1.2": "",
    "2.0": "subtask1",
}


def _resolve_cupt_path(
    data_root: str,
    version: str,
    language: str,
    split: str,
) -> Optional[str]:
    """
    Resolve the .cupt file path for a given PARSEME version, handling
    different directory layouts across editions.

    Returns the path if it exists, None otherwise.
    """
    subdir = VERSION_SUBDIR.get(version, "")
    if subdir:
        base = os.path.join(data_root, version, subdir, language)
    else:
        base = os.path.join(data_root, version, language)

    # Try standard filename first
    cupt_file = os.path.join(base, f"{split}.cupt")
    if os.path.exists(cupt_file):
        return cupt_file

    # PARSEME 2.0 uses "test.blind.cupt" (no gold labels) instead of "test.cupt"
    if split == "test":
        blind_file = os.path.join(base, "test.blind.cupt")
        if os.path.exists(blind_file):
            logger.warning(
                f"PARSEME {version}/{language}: using test.blind.cupt "
                f"(no gold MWE annotations — test-only evaluation not possible)"
            )
            return blind_file

    return None


def load_multi_version_sentences(
    data_root: str,
    versions: List[str],
    language: str,
    split: str,
    normalize_diacritics: bool = False,
) -> List[Dict]:
    """
    Load and deduplicate sentences from multiple PARSEME editions.

    Combines .cupt data from all specified PARSEME editions for a given
    language and split, deduplicating by sentence text (word sequence).
    When duplicates are found, the version appearing later in the list
    takes priority (assumed to have better/updated annotations).

    Handles different directory layouts:
    - 1.1/1.2: {root}/{version}/{LANG}/{split}.cupt
    - 2.0:     {root}/2.0/subtask1/{LANG}/{split}.cupt

    Args:
        data_root: Root directory containing version subdirectories
                   (e.g., 'data/raw/sharedtask-data').
        versions: List of version strings to combine (e.g., ['1.1', '1.2', '2.0']).
        language: Language code (e.g., 'RO').
        split: Data split ('train', 'dev', 'test').
        normalize_diacritics: Whether to normalize Romanian diacritics.

    Returns:
        Deduplicated list of sentence dictionaries.
    """
    seen_sentences = {}  # word_tuple -> sentence_dict
    version_counts = {}

    for version in versions:
        cupt_file = _resolve_cupt_path(data_root, version, language, split)
        if cupt_file is None:
            logger.info(
                f"PARSEME {version}/{language}/{split}.cupt not found, skipping"
            )
            continue

        sentences = parse_cupt_file(cupt_file, normalize_diacritics=normalize_diacritics)
        count_new = 0
        count_dup = 0

        for sent in sentences:
            key = tuple(sent["words"])
            if key not in seen_sentences:
                count_new += 1
            else:
                count_dup += 1
            # Later versions overwrite earlier ones (better annotations)
            seen_sentences[key] = sent

        version_counts[version] = {"total": len(sentences), "new": count_new, "duplicate": count_dup}
        logger.info(
            f"PARSEME {version}/{language}/{split}: "
            f"{len(sentences)} sentences ({count_new} new, {count_dup} overlapping)"
        )

    total = len(seen_sentences)
    logger.info(
        f"Combined {language} {split}: {total} unique sentences "
        f"from {len(version_counts)} editions {list(version_counts.keys())}"
    )

    return list(seen_sentences.values())


# ============================================================================
# PyTorch Datasets
# ============================================================================


class MWEDataset(TorchDataset):
    """
    PyTorch Dataset for PARSEME MWE detection (single language).

    Pre-tokenizes all sentences with subword tokenizer and aligns labels.

    Args:
        sentences: List of parsed sentence dictionaries.
        tokenizer: HuggingFace pretrained tokenizer.
        max_length: Maximum sequence length.
        language_id: Language ID for adversarial training (None for monolingual).
    """

    def __init__(
        self,
        sentences: List[Dict],
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        language_id: Optional[int] = None,
    ):
        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.language_id = language_id

        # Pre-tokenize all sentences
        self.encodings = []
        for sent in sentences:
            encoding = tokenize_and_align_labels(
                words=sent["words"],
                labels=sent["labels"],
                tokenizer=tokenizer,
                max_length=max_length,
                label_to_id=LABEL_TO_ID,
            )
            self.encodings.append(encoding)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        encoding = self.encodings[idx]

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(encoding["labels"], dtype=torch.long),
        }

        if self.language_id is not None:
            item["language_id"] = torch.tensor(self.language_id, dtype=torch.long)

        return item


class MultilingualMWEDataset(TorchDataset):
    """
    Combined multilingual dataset for adversarial training.

    Merges training data from all specified PARSEME languages.
    Supports loading from multiple PARSEME editions with deduplication.
    Each sample includes a language_id for adversarial language discrimination.

    Args:
        data_dir: Root directory containing language subdirectories (single version).
        languages: List of language codes to include.
        split: Data split ('train', 'dev', 'test').
        tokenizer: HuggingFace pretrained tokenizer.
        max_length: Maximum sequence length.
        normalize_diacritics: Whether to normalize Romanian diacritics.
        data_root: Root dir for multi-version loading (e.g., 'data/raw/sharedtask-data').
        parseme_versions: List of versions to combine (e.g., ['1.1', '1.2', '2.0']).
    """

    def __init__(
        self,
        data_dir: str,
        languages: List[str],
        split: str,
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        normalize_diacritics: bool = True,
        data_root: Optional[str] = None,
        parseme_versions: Optional[List[str]] = None,
    ):
        self.all_items = []
        self.language_counts = {}

        for lang in languages:
            normalize = normalize_diacritics and lang == "RO"

            # Multi-version: combine from all editions
            if data_root and parseme_versions and len(parseme_versions) > 0:
                sentences = load_multi_version_sentences(
                    data_root=data_root,
                    versions=parseme_versions,
                    language=lang,
                    split=split,
                    normalize_diacritics=normalize,
                )
            else:
                # Single version fallback
                cupt_file = os.path.join(data_dir, lang, f"{split}.cupt")
                if not os.path.exists(cupt_file):
                    logger.warning(f"File not found: {cupt_file}, skipping {lang}")
                    continue
                sentences = parse_cupt_file(cupt_file, normalize_diacritics=normalize)

            if not sentences:
                logger.warning(f"No sentences found for {lang} ({split}), skipping")
                continue

            lang_id = LANGUAGE_TO_ID.get(lang, 0)
            dataset = MWEDataset(sentences, tokenizer, max_length, language_id=lang_id)

            self.language_counts[lang] = len(dataset)
            for i in range(len(dataset)):
                self.all_items.append(dataset[i])

        logger.info(f"Loaded multilingual {split} dataset: {self.language_counts}")
        logger.info(f"Total samples: {len(self.all_items)}")

    def __len__(self):
        return len(self.all_items)

    def __getitem__(self, idx):
        return self.all_items[idx]


def load_dataset(
    data_dir: str,
    language: str,
    split: str,
    tokenizer: AutoTokenizer,
    max_length: int = 256,
    normalize_diacritics: bool = True,
    data_root: Optional[str] = None,
    parseme_versions: Optional[List[str]] = None,
) -> Tuple[MWEDataset, List[Dict]]:
    """
    Load a single-language PARSEME dataset, optionally from multiple editions.

    When data_root and parseme_versions are provided, loads and deduplicates
    sentences from all specified PARSEME editions. Otherwise falls back to
    loading from a single data_dir.

    Args:
        data_dir: Root directory containing language subdirectories (single version).
        language: Language code (e.g., 'RO').
        split: Data split ('train', 'dev', 'test').
        tokenizer: HuggingFace pretrained tokenizer.
        max_length: Maximum sequence length.
        normalize_diacritics: Whether to normalize Romanian diacritics.
        data_root: Root dir for multi-version loading (e.g., 'data/raw/sharedtask-data').
        parseme_versions: List of versions to combine (e.g., ['1.1', '1.2', '2.0']).

    Returns:
        Tuple of (MWEDataset, list of parsed sentences).
    """
    normalize = normalize_diacritics and language == "RO"

    if data_root and parseme_versions and len(parseme_versions) > 0:
        sentences = load_multi_version_sentences(
            data_root=data_root,
            versions=parseme_versions,
            language=language,
            split=split,
            normalize_diacritics=normalize,
        )
    else:
        cupt_file = os.path.join(data_dir, language, f"{split}.cupt")
        sentences = parse_cupt_file(cupt_file, normalize_diacritics=normalize)

    dataset = MWEDataset(sentences, tokenizer, max_length)
    logger.info(f"Loaded {language} {split}: {len(sentences)} sentences")

    return dataset, sentences
