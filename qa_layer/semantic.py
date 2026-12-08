from __future__ import annotations

from dataclasses import dataclass

from .arabic import normalize_arabic
from .embeddings import EmbeddingBackend
from .metrics import SimilarityMetrics, cosine_similarity, fuzzy_similarity
from .schemas import CheckResult, Issue


@dataclass
class SemanticCheck:
    result: CheckResult
    metrics: SimilarityMetrics


def semantic_similarity_check(
    source_arabic: str,
    back_arabic: str | None,
    english: str,
    embedding_backend: EmbeddingBackend,
    config,
    reference_english: str | None = None,
) -> SemanticCheck:
    issues: list[Issue] = []
    metrics = SimilarityMetrics()

    source_normalized = normalize_arabic(source_arabic)
    back_normalized = normalize_arabic(back_arabic or "")

    if back_normalized:
        metrics.fuzzy = fuzzy_similarity(source_normalized, back_normalized)

        vectors = embedding_backend.embed([source_arabic, back_arabic or ""])
        metrics.cosine = cosine_similarity(vectors[0], vectors[1])

        if metrics.fuzzy < config.min_fuzzy_similarity:
            issues.append(Issue(
                code="low_fuzzy_back_similarity",
                severity="medium",
                message="Back-translation differs substantially from the Arabic source under fuzzy matching.",
                evidence=f"Fuzzy similarity: {metrics.fuzzy:.1f}",
                recommendation="Review for omission, addition, or semantic drift.",
            ))

        if metrics.cosine < config.min_embedding_similarity:
            issues.append(Issue(
                code="low_embedding_back_similarity",
                severity="medium",
                message="Back-translation is semantically distant from the Arabic source.",
                evidence=f"Embedding cosine similarity: {metrics.cosine:.3f}",
                recommendation="Review for semantic drift, omission, or inaccurate rendering.",
            ))

    if reference_english:
        reference_scores = _reference_metrics(english, reference_english)
        metrics.bleu = reference_scores.bleu
        metrics.chrf = reference_scores.chrf
        metrics.ter = reference_scores.ter

    return SemanticCheck(
        CheckResult(not issues, issues, metrics.__dict__),
        metrics,
    )


def _reference_metrics(translation: str, reference: str):
    from .metrics import reference_metrics

    return reference_metrics(translation, reference)