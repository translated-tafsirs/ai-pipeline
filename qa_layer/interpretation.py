from __future__ import annotations

import re

from .arabic import normalize_arabic
from .schemas import CheckResult, Issue


# English marker -> Arabic equivalents that legitimately justify it.
_EXPLANATORY_PAIRS = [
    ("this means", ["اي", "أي", "يعني", "بمعنى"]),
    ("that is", ["اي", "أي", "يعني", "بمعنى"]),
    ("in other words", ["اي", "أي", "يعني", "بمعنى"]),
    ("which means", ["اي", "أي", "يعني", "بمعنى"]),
    ("therefore", ["لذلك", "فان", "فإن", "اذن"]),
    ("thus", ["لذلك", "فان", "فإن", "اذن"]),
    ("because", ["لان", "لأن", "بسبب", "لان"]),
    ("clearly", ["بوضوح", "بيّن", "بين"]),
    ("obviously", ["بوضوح", "بيّن", "بين"]),
    ("undoubtedly", ["لا شك", "بلا شك", "باليقين"]),
    ("certainly", ["بالتأكيد", "باليقين", "لا شك"]),
    ("it is clear that", ["بوضوح", "بيّن", "بين"]),
]

_ABSOLUTE_PAIRS = [
    ("all", ["كل", "جميع", "جميعا"]),
    ("every", ["كل", "جميع", "جميعا"]),
    ("always", ["دائما", "ابدا", "كل وقت"]),
    ("never", ["ابدا", "ليس ابدا", "لا ابدا"]),
    ("only", ["فقط", "حصر", "لا سوى", "الا"]),
    ("none", ["لا احد", "لا شيء", "لا"]),
]


def _contains_any(text: str, markers: list[str]) -> bool:
    normalized = normalize_arabic(text)

    return any(
        marker in normalized or marker in normalized.split()
        for marker in markers
    )


def interpretation_check(
    source_arabic: str,
    english: str,
    back_arabic: str | None,
) -> CheckResult:
    issues: list[Issue] = []
    english_lower = (english or "").lower()

    combined_arabic = f"{source_arabic or ''} {back_arabic or ''}"

    for english_marker, arabic_markers in _EXPLANATORY_PAIRS:
        if english_marker not in english_lower:
            continue

        if _contains_any(combined_arabic, arabic_markers):
            continue

        issues.append(Issue(
            code="possible_over_interpretation",
            severity="medium",
            message=(
                "The English translation contains explanatory language that "
                "may not be explicitly supported by the Arabic source."
            ),
            evidence=f"English marker: '{english_marker}'",
            translation_span=english_marker,
            recommendation=(
                "Check whether the explanatory statement is supported by the "
                "Arabic source."
            ),
        ))
        break

    for english_marker, arabic_markers in _ABSOLUTE_PAIRS:
        pattern = rf"\b{re.escape(english_marker)}\b"

        if not re.search(pattern, english_lower):
            continue

        if _contains_any(combined_arabic, arabic_markers):
            continue

        issues.append(Issue(
            code="possible_unsupported_absolute_claim",
            severity="medium",
            message=(
                "The English translation contains an absolute claim that may "
                "not be supported by the Arabic source."
            ),
            evidence=f"English marker: '{english_marker}'",
            recommendation=(
                "Check whether a qualification is more faithful to the Arabic."
            ),
        ))
        break

    return CheckResult(not issues, issues, {})