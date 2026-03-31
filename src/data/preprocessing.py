"""
Text preprocessing utilities for Romanian MWE detection.

Handles Romanian diacritics normalization and text cleaning as described in:
"Romanian Multiword Expression Detection Using Multilingual Adversarial Training
and Lateral Inhibition" (Avram et al., 2023)

The paper notes: "text preprocessing which consisted of things like replacing the
letters with diacritics in Romanian to the standard used in pre-training or making
sure that the tokenizer produces cased subtokens."

See: https://github.com/dumitrescustefan/Romanian-Transformers
"""

import re
import unicodedata


# Romanian diacritics mapping: old/cedilla forms -> comma-below forms
# Romanian BERT models (RoBERT) are pretrained with comma-below diacritics (ș, ț)
# rather than cedilla forms (ş, ţ), which appear in some Romanian texts.
DIACRITICS_MAP = {
    "\u015f": "\u0219",  # ş (s-cedilla) -> ș (s-comma-below)
    "\u0163": "\u021b",  # ţ (t-cedilla) -> ț (t-comma-below)
    "\u015e": "\u0218",  # Ş (S-cedilla) -> Ș (S-comma-below)
    "\u0162": "\u021a",  # Ţ (T-cedilla) -> Ț (T-comma-below)
}


def normalize_romanian_diacritics(text: str) -> str:
    """
    Normalize Romanian diacritics from cedilla forms to comma-below forms.

    This is critical for Romanian models pretrained with standard diacritics.
    Without this normalization, the tokenizer may produce incorrect subwords.

    Args:
        text: Input text that may contain cedilla-form diacritics.

    Returns:
        Text with normalized diacritics.
    """
    for old_char, new_char in DIACRITICS_MAP.items():
        text = text.replace(old_char, new_char)
    return text


def clean_text(text: str) -> str:
    """
    Clean text by normalizing unicode and removing extra whitespace.

    Args:
        text: Input text to clean.

    Returns:
        Cleaned text.
    """
    # Normalize unicode characters to NFC form
    text = unicodedata.normalize("NFC", text)
    # Collapse multiple whitespace to single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_token(token: str, normalize_diacritics: bool = True) -> str:
    """
    Preprocess a single token.

    Args:
        token: Input token string.
        normalize_diacritics: Whether to normalize Romanian diacritics.

    Returns:
        Preprocessed token.
    """
    if normalize_diacritics:
        token = normalize_romanian_diacritics(token)
    return token
