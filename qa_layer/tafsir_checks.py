from __future__ import annotations

import re

from .arabic import normalize_arabic
from .schemas import CheckResult, Issue


_HADITH_MARKERS = [
    "قال رسول الله",
    "قال النبي",
    "عن",
    "حدثنا",
    "أخبرنا",
    "روى",
    "صلى الله عليه وسلم",
    "رضي الله عنه",
]

# These are divine references or Quran-introduction formulas, not scholarly
# attributions. They must not trigger attribution-loss warnings.
_AR_DIVINE_REFERENCES = {
    "الله",
    "الله",
    "تعالى",
    "سبحانه",
    "جل",
    "الرحمن",
    "الرحيم",
}

_AR_SCHOLAR_ATTRIBUTION_RE = re.compile(
    r"(?:قال|وقال|عن|حدثنا|أخبرنا|روى)\s+([\u0600-\u06FF]+)"
)

_EN_ATTRIBUTION_RE = re.compile(
    r"\b(?:said|says|said|reported|narrated|according to|related)\b"
    r"(?:\s+(?:that|from|by))?\s+([A-Z][A-Za-z’'-]+)"
)


def quran_quote_check(
    source_quote: str,
    expected_english: str | None,
    actual_english: str | None,
) -> CheckResult:
    issues: list[Issue] = []

    if not expected_english:
        issues.append(Issue(
            code="quran_quote_missing",
            severity="critical",
            message=(
                "A Quranic quotation could not be resolved to a published "
                "translation."
            ),
            evidence=source_quote,
            recommendation=(
                "Route for human verification; do not AI-translate the quotation."
            ),
        ))

        return CheckResult(False, issues, {})

    actual = (actual_english or "").strip()
    expected = expected_english.strip()

    if actual != expected:
        issues.append(Issue(
            code="quran_quote_altered",
            severity="critical",
            message="The Quranic quotation was altered or paraphrased.",
            evidence=f"Expected published rendering: {expected}",
            translation_span=actual,
            recommendation="Restore the published translation exactly.",
        ))

    return CheckResult(
        not issues,
        issues,
        {"quote_length": len(actual)},
    )


def hadith_boundary_check(
    source_arabic: str,
    english: str,
) -> CheckResult:
    issues: list[Issue] = []
    normalized = normalize_arabic(source_arabic)

    markers = [
        marker
        for marker in _HADITH_MARKERS
        if normalize_arabic(marker) in normalized
    ]

    if markers:
        issues.append(Issue(
            code="possible_hadith_boundary",
            severity="medium",
            message=(
                "The segment may contain hadith material or a narration boundary."
            ),
            evidence=f"Markers detected: {markers}",
            recommendation=(
                "Verify that narration is not presented as the tafsir author's "
                "own explanation."
            ),
        ))

    return CheckResult(
        not issues,
        issues,
        {"hadith_markers": markers},
    )


def attribution_check(
    source_arabic: str,
    english: str,
) -> CheckResult:
    issues: list[Issue] = []
    normalized = normalize_arabic(source_arabic)

    arabic_attributions: list[str] = []

    for match in _AR_SCHOLAR_ATTRIBUTION_RE.finditer(normalized):
        candidate = match.group(1)

        if candidate in _AR_DIVINE_REFERENCES:
            continue

        arabic_attributions.append(candidate)

    english_attributions = [
        match.group(1)
        for match in _EN_ATTRIBUTION_RE.finditer(english or "")
    ]

    if arabic_attributions and not english_attributions:
        issues.append(Issue(
            code="possible_attribution_loss",
            severity="high",
            message=(
                "The Arabic source contains a scholarly or narratorial "
                "attribution, but no corresponding attribution was detected "
                "in English."
            ),
            evidence=f"Arabic attributions: {arabic_attributions[:10]}",
            recommendation=(
                "Verify that the opinion or narration is correctly attributed."
            ),
        ))

    return CheckResult(
        not issues,
        issues,
        {
            "arabic_attributions": arabic_attributions[:20],
            "english_attributions": english_attributions[:20],
        },
    )