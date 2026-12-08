from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .arabic import arabic_tokens
from .schemas import CheckResult, Issue


@dataclass(frozen=True)
class Term:
    ar: str
    en: str
    alternatives: tuple[str, ...]
    strict: bool


class TerminologyPolicy:
    def __init__(self, terms: list[Term]):
        self.terms = terms
        self._indexed = [
            (term, arabic_tokens(term.ar))
            for term in terms
            if arabic_tokens(term.ar)
        ]

    @classmethod
    def from_json(cls, path: str | Path) -> "TerminologyPolicy":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))

        entries = (
            payload.get("entries", payload)
            if isinstance(payload, dict)
            else payload
        )

        return cls([
            Term(
                ar=item["ar"],
                en=item["en"],
                alternatives=tuple(item.get("alts", [])),
                strict=bool(item.get("strict", False)),
            )
            for item in entries
        ])

    def find(self, arabic: str) -> list[Term]:
        tokens = arabic_tokens(arabic)
        found: list[Term] = []

        for term, term_tokens in self._indexed:
            size = len(term_tokens)

            for index in range(len(tokens) - size + 1):
                window = tokens[index:index + size]

                if window == list(term_tokens):
                    found.append(term)
                    break

        return found

    @staticmethod
    def _present(term: Term, english: str) -> bool:
        candidates = [term.en, *term.alternatives]

        for candidate in candidates:
            pattern = r"(?<!\w)" + re.escape(candidate) + r"(?!\w)"

            if re.search(pattern, english or "", re.IGNORECASE):
                return True

        return False


def terminology_check(
    source_arabic: str,
    english: str,
    policy: TerminologyPolicy,
) -> CheckResult:
    issues: list[Issue] = []
    found = policy.find(source_arabic)

    for term in found:
        if policy._present(term, english):
            continue

        issues.append(Issue(
            code=(
                "critical_glossary_violation"
                if term.strict
                else "glossary_violation"
            ),
            severity="critical" if term.strict else "high",
            message=(
                f"Required terminology was not rendered as specified: {term.ar}."
            ),
            evidence=(
                f"Expected: {term.en}; alternatives: {list(term.alternatives)}"
            ),
            source_span=term.ar,
            recommendation=f"Use '{term.en}' or an approved alternative.",
            metadata={
                "term_ar": term.ar,
                "required_en": term.en,
                "approved_alternatives": list(term.alternatives),
                "strict": term.strict,
            },
        ))

    return CheckResult(
        not issues,
        issues,
        {"terms_found": [term.ar for term in found]},
    )