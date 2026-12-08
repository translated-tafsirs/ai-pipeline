from __future__ import annotations

from .extraction import extract
from .schemas import CheckResult, Issue


def _missing(source: list[str], target: list[str]) -> list[str]:
    target_set = set(target)
    return [item for item in source if item not in target_set]


def preservation_check(
    source_arabic: str,
    english: str,
    back_arabic: str | None,
    config,
) -> CheckResult:
    issues: list[Issue] = []
    metrics: dict[str, object] = {}

    source = extract(source_arabic, "ar")
    translation = extract(english, "en")
    back = extract(back_arabic or "", "ar")

    missing_digits = _missing(source.digits, translation.digits)
    extra_digits = _missing(translation.digits, source.digits)

    if missing_digits:
        issues.append(Issue(
            code="number_mismatch",
            severity="high",
            message=(
                "One or more numeric values in the Arabic source are absent "
                "from the English translation."
            ),
            evidence=f"Missing: {missing_digits}",
            metadata={
                "source_numbers": source.digits,
                "translation_numbers": translation.digits,
                "back_numbers": back.digits,
            },
            recommendation=(
                "Verify whether a number, date, count, or reference was omitted."
            ),
        ))

    if extra_digits:
        issues.append(Issue(
            code="number_mismatch",
            severity="medium",
            message=(
                "The English translation contains numeric values not found "
                "in the Arabic source."
            ),
            evidence=f"Added: {extra_digits}",
            recommendation=(
                "Verify whether a number was added or incorrectly rendered."
            ),
        ))

    missing_refs = _missing(source.references, translation.references)

    if missing_refs:
        issues.append(Issue(
            code="reference_mismatch",
            severity="high",
            message=(
                "Quran, hadith, or other references in the Arabic source are "
                "absent from the English translation."
            ),
            evidence=f"Missing references: {missing_refs}",
            recommendation="Restore or verify the missing reference.",
        ))

    source_names = set(source.names)
    translation_names = set(translation.names)

    missing_names = [
        name
        for name in source_names
        if name not in translation_names and len(name) >= 4
    ]

    if missing_names:
        issues.append(Issue(
            code="name_mismatch",
            severity="medium",
            message=(
                "Possible proper name or scholar attribution missing from "
                "the English translation."
            ),
            evidence=f"Unmatched source names: {missing_names[:10]}",
            recommendation=(
                "Check whether a scholar, narrator, or proper name was omitted "
                "or transliterated differently."
            ),
        ))

    missing_negations = _missing(source.negations, translation.negations)

    if missing_negations:
        issues.append(Issue(
            code="possible_negation_loss",
            severity="high",
            message=(
                "A negation present in the Arabic source may be missing from "
                "the English translation."
            ),
            evidence=f"Arabic negation markers: {missing_negations}",
            recommendation=(
                "Check whether negation reverses or weakens the meaning."
            ),
        ))

    missing_conditions = _missing(source.conditions, translation.conditions)

    if missing_conditions:
        issues.append(Issue(
            code="possible_condition_loss",
            severity="high",
            message=(
                "A conditional expression in the Arabic source may be missing "
                "from the English translation."
            ),
            evidence=f"Arabic condition markers: {missing_conditions}",
            recommendation=(
                "Check whether a condition, exception, or qualification was omitted."
            ),
        ))

    missing_modality = _missing(source.modality, translation.modality)

    if missing_modality:
        issues.append(Issue(
            code="possible_modality_change",
            severity="medium",
            message=(
                "A modal or normative expression may have changed between "
                "Arabic and English."
            ),
            evidence=f"Arabic modality markers: {missing_modality}",
            recommendation=(
                "Check whether obligation, permission, possibility, or "
                "prohibition was preserved."
            ),
        ))

    metrics.update({
        "source_numbers": source.digits,
        "translation_numbers": translation.digits,
        "back_numbers": back.digits,
        "source_references": source.references,
        "translation_references": translation.references,
        "source_names_sample": source.names[:20],
        "translation_names_sample": translation.names[:20],
    })

    return CheckResult(not issues, issues, metrics)