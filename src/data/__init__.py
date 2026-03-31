"""
Data module for PARSEME MWE detection.
Provides dataset loading, preprocessing, and tokenization utilities.
Supports PARSEME editions 1.1, 1.2, and 2.0.
"""

from src.data.dataset import (
    MWEDataset,
    MultilingualMWEDataset,
    load_dataset,
    load_multi_version_sentences,
    parse_cupt_file,
    collect_training_mwes,
    LABEL_LIST,
    LABEL_TO_ID,
    ID_TO_LABEL,
    LANGUAGE_CODES,
    LANGUAGE_TO_ID,
    VERSION_SUBDIR,
)

__all__ = [
    "MWEDataset",
    "MultilingualMWEDataset",
    "load_dataset",
    "load_multi_version_sentences",
    "parse_cupt_file",
    "collect_training_mwes",
    "LABEL_LIST",
    "LABEL_TO_ID",
    "ID_TO_LABEL",
    "LANGUAGE_CODES",
    "LANGUAGE_TO_ID",
    "VERSION_SUBDIR",
]
