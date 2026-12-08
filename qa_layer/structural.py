from __future__ import annotations

import re

from .arabic import arabic_tokens, english_tokens
from .schemas import CheckResult, Issue


_NOTE_PATTERNS = [
    r"^\s*note\s*:",
    r"^\s*translation\s*:",
    r"^\s*explanation\s*:",
    r"^\s*translator('|’)s note\s*:",
    r"^#+\s",
]

_ENGLISH_WORDS = re.compile(r"\b[a-zA-Z]+\b")


def structural_check(
    source_arabic: str,
    english: str,
    config,
) -> CheckResult:
    issues: list[Issue] = []
    metrics: dict[str, float | int] = {}

    arabic_words = arabic_tokens(source_arabic)
    english_words = english_tokens(english)

    metrics["source_words"] = len(arabic_words)
    metrics["english_words"] = len(english_words)

    if not english or not english.strip():
        issues.append(Issue(
            code="empty_translation",
            severity="critical",
            message="The English translation is empty.",
            recommendation="Request a new translation.",
        ))

        return CheckResult(False, issues, metrics)

    if arabic_words:
        ratio = len(english_words) / len(arabic_words)
        metrics["length_ratio"] = round(ratio, 3)

        low_warn, high_warn = config.length_ratio_warn
        low_error, high_error = config.length_ratio_error

        if len(arabic_words) >= config.min_arabic_words_for_ratio:
            if not (low_error <= ratio <= high_error):
                code = (
                    "possible_omission"
                    if ratio < low_error
                    else "possible_addition"
                )

                issues.append(Issue(
                    code=code,
                    severity="high",
                    message=(
                        "Translation length is extreme relative to the Arabic source."
                    ),
                    evidence=f"English/Arabic word ratio: {ratio:.2f}",
                    recommendation=(
                        "Check for missing content or unsupported expansion."
                    ),
                ))

            elif not (low_warn <= ratio <= high_warn):
                issues.append(Issue(
                    code="length_ratio_warning",
                    severity="low",
                    message=(
                        "Translation length differs noticeably from the Arabic source."
                    ),
                    evidence=f"English/Arabic word ratio: {ratio:.2f}",
                    recommendation=(
                        "Review for omission, expansion, or legitimate idiomatic variation."
                    ),
                ))

    for pattern in _NOTE_PATTERNS:
        if re.search(pattern, english, re.IGNORECASE | re.MULTILINE):
            issues.append(Issue(
                code="translator_note_leakage",
                severity="medium",
                message=(
                    "The translation appears to contain translator commentary "
                    "or output labels."
                ),
                recommendation="Remove translator notes from the translation.",
            ))
            break

    if len(_ENGLISH_WORDS.findall(english)) == 0:
        issues.append(Issue(
            code="wrong_language",
            severity="critical",
            message="No English words were detected in the translation.",
            recommendation="Ensure the output is English.",
        ))

    return CheckResult(not issues, issues, metrics)