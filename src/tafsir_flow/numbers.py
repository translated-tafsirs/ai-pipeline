"""Number checking: extract numeric facts, compare source vs translation.

This is the deterministic part of the pipeline's verification story.
An LLM critic *might* notice a changed number; this code *will* notice.

Policy:
1. Verse references ("2:255") are atomic tokens, compared as multisets
   (order doesn't matter, count does).
2. Bare numbers are compared as multisets of integer values, so Arabic-Indic
   "٧٠" in the source and "70" in the translation count as the same number,
   and a dropped or duplicated occurrence is caught.
3. What is deliberately NOT caught: numbers written as words ("سبع آيات"
   vs "seven verses"). That needs an Arabic numeral-word parser (future work).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from tafsir_flow import arabic


@dataclass
class NumberFacts:
    """The numeric content of one text: verse refs and bare numbers."""

    verse_refs: list[str] = field(default_factory=list)
    digits: list[int] = field(default_factory=list)

    @classmethod
    def from_text(cls, text: str) -> NumberFacts:
        return cls(
            verse_refs=arabic.extract_verse_refs(text),
            digits=arabic.extract_digits(text),
        )


def compare_numbers(source: NumberFacts, target: NumberFacts) -> list[str]:
    """Human-readable problems where the translation's numbers differ.

    Empty list means the numeric content matches. Comparison is symmetric
    on multisets: missing AND extra occurrences are both reported.
    """
    problems: list[str] = []

    missing_refs = Counter(source.verse_refs) - Counter(target.verse_refs)
    extra_refs = Counter(target.verse_refs) - Counter(source.verse_refs)
    for ref, n in sorted(missing_refs.items()):
        problems.append(
            f"Verse reference {ref} appears in the source but not in the translation"
            + (f" ({n} occurrence(s) missing)" if n > 1 else "")
        )
    for ref, n in sorted(extra_refs.items()):
        problems.append(
            f"Verse reference {ref} appears in the translation but not in the source"
            + (f" ({n} extra occurrence(s))" if n > 1 else "")
        )

    missing_digits = Counter(source.digits) - Counter(target.digits)
    extra_digits = Counter(target.digits) - Counter(source.digits)
    for value, n in sorted(missing_digits.items()):
        problems.append(f"The number {value} occurs {n} time(s) less than in the source")
    for value, n in sorted(extra_digits.items()):
        problems.append(f"The number {value} occurs {n} time(s) more than in the source")

    return problems
