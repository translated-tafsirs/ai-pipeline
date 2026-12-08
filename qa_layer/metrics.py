from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz
from sacrebleu.metrics import BLEU, CHRF, TER


@dataclass
class SimilarityMetrics:
    cosine: float | None = None
    fuzzy: float | None = None
    bleu: float | None = None
    chrf: float | None = None
    ter: float | None = None


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return 0.0

    return float(np.dot(left, right))


def fuzzy_similarity(source: str, candidate: str) -> float:
    return float(fuzz.token_set_ratio(source or "", candidate or ""))


def reference_metrics(
    translation: str,
    reference: str,
) -> SimilarityMetrics:
    """Use only when a trusted human or published reference exists."""

    metrics = SimilarityMetrics()

    if not translation.strip() or not reference.strip():
        return metrics

    bleu = BLEU()
    chrf = CHRF()
    ter = TER()

    metrics.bleu = bleu.corpus_score([translation], [[reference]]).score
    metrics.chrf = chrf.corpus_score([translation], [[reference]]).score
    metrics.ter = ter.corpus_score([translation], [[reference]]).score

    return metrics