# storage of the adjustable settings: the model used for the backtranslation, the model for embedding, similarity thresholds, warning rules

from __future__ import annotations

import os # retrieve env variables such as model type
from dataclasses import dataclass

def _env(name: str, default):
    value = os.getenv(name)
    return default if value in (None, "") else value

@dataclass
class QAConfig:
    backtranslator_model: str = _env(
        "BACKTRANSLATOR_MODEL",
        "gemini/gemini-3.5-flash-lite",
    )

    embedding_backend: str = _env("QA_EMBEDDING_BACKEND", "sentence_transformers")
    embedding_model: str = _env(
        "QA_EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    temperature: float = 0.0 # level of determination vs variation
    timeout: int = 120
    max_retries: int = 3

    min_embedding_similarity: float = 0.75
    min_fuzzy_similarity: float = 40.0

    min_arabic_words_for_ratio: int = 6
    length_ratio_warn: tuple[float, float] = (0.9, 3.0)
    length_ratio_error: tuple[float, float] = (0.45, 4.5)

    critical_codes: tuple[str, ...] = (
        "empty_translation",
        "malformed_output",
        "wrong_language",
        "quran_quote_altered",
        "quran_quote_missing",
        "critical_glossary_violation",
    )

    high_codes: tuple[str, ...] = (
        "number_mismatch",
        "name_mismatch",
        "reference_mismatch",
        "possible_negation_loss",
        "possible_condition_loss",
        "possible_modality_change",
        "possible_omission",
        "possible_addition",
        "glossary_violation",
    )