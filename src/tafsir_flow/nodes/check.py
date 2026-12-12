"""Deterministic checks on the translated text (no LLM).

Three nodes, one file — they run back-to-back after the critic:

* TerminologyCheckNode — did every glossary term that occurs in the Arabic
  actually make it into the translation? A term counts as covered when its
  canonical translation appears in the translation (normalized substring:
  case, diacritics and spacing are ignored).
* NumbersCheckNode — do verse references and numbers in the translation
  match the source exactly (multiset comparison)?
* SanityCheckNode — is the translation non-empty, free of leaked prompt
  text, still split into paragraphs and headings, and in the target
  language (lingua)?

DRY RUN   The echo "translation" is the Arabic itself, so the language
          check is off; the other checks run.

Number policy:
1. Verse references ("2:255") are atomic tokens, compared as multisets
   (order doesn't matter, count does).
2. Bare numbers are compared as multisets of integer values, so Arabic-Indic
   "٧٠" in the source and "70" in the translation count as the same number,
   and a dropped or duplicated occurrence is caught.
3. Numbers written as words are not recognised: "٧٠" translated as
   "seventy" is reported as a missing 70 (and "سبع" as "7" as an extra 7).
   Handling that needs a number-word parser on both sides.

ROLE      Verification against the source.
READS     CHUNKS, GLOSSARY
WRITES    PROBLEMS["terminology"] / PROBLEMS["numbers"] / PROBLEMS["sanity"]
NOTE      Pure code (no LLM); all three run every review round.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cache

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow import arabic
from tafsir_flow.arabic import contains_term
from tafsir_flow.glossary_file import GlossaryFile
from tafsir_flow.schemas import Chunk, Problem
from tafsir_flow.store import Store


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


class TerminologyCheckNode(AsyncNode):
    async def prep_async(self, shared: dict) -> dict:
        return {"chunks": shared[Store.CHUNKS], "glossary": shared[Store.GLOSSARY]}

    async def exec_async(self, prep: dict) -> list[Problem]:
        problems: list[Problem] = []
        glossary: GlossaryFile = prep["glossary"]
        for chunk in prep["chunks"]:
            if not chunk.translation.strip():
                continue
            for arabic_term, translation in glossary.relevant(chunk.text).items():
                if contains_term(chunk.translation, translation):
                    continue
                problems.append(
                    Problem(
                        chunk_id=chunk.chunk_id,
                        kind="terminology",
                        severity="major",
                        quote=translation,
                        explanation=(
                            f"Glossary binds '{arabic_term}' to '{translation}', "
                            f"but the translation does not use it here."
                        ),
                        suggestion=f"Use '{translation}' for '{arabic_term}'.",
                    )
                )
        return problems

    async def post_async(self, shared: dict, _, problems: list[Problem]) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.TERMINOLOGY] = problems
        return "default"


class NumbersCheckNode(AsyncNode):
    async def prep_async(self, shared: dict) -> list[Chunk]:
        return [chunk for chunk in shared[Store.CHUNKS] if chunk.translation.strip()]

    async def exec_async(self, chunks: list[Chunk]) -> list[list[Problem]]:
        # regexes only: both sides are recomputed every round, which is cheap
        results = []
        for chunk in chunks:
            source_facts = NumberFacts.from_text(chunk.text)
            target_facts = NumberFacts.from_text(chunk.translation)
            results.append([
                Problem(
                    chunk_id=chunk.chunk_id,
                    kind="number",
                    severity="major",
                    quote="",  # numeric diffs have no single offending span
                    explanation=message,
                )
                for message in compare_numbers(source_facts, target_facts)
            ])
        return results

    async def post_async(self, shared: dict, _, results) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.NUMBERS] = [
            p for group in results for p in group
        ]
        return "default"


# --------------------------------------------------------------- sanity checks

# Text from the prompts that must never appear in a translation.
_LEAK_MARKERS = (
    "<tafsir>", "</tafsir>", "<arabic_source>", "</arabic_source>",
    "<current_translation>", "</current_translation>", "<translation>", "</translation>",
    "<problems>", "</problems>", "<verses>", "</verses>",
    "# Translation Instructions", "# Source Reference", "# Target Reference",
)
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"(?m)^#{1,6} ")
# Shorter texts carry too little signal for language identification.
_MIN_CHARS_FOR_LANGUAGE = 200
# Parenthesized transliterations such as "(al-raḥma al-ʿāmma)" make lingua
# read transliteration-heavy English as Tagalog or Danish; they are dropped
# before detection.
_PARENTHESIZED = re.compile(r"\([^()]*\)")


def _paragraphs(text: str) -> int:
    return sum(1 for block in _PARAGRAPH_SPLIT.split(text.strip()) if block.strip())


def _target_language(code: str):
    """lingua's Language for a profile code ("en", "pt-BR"); None if unsupported."""
    from lingua import IsoCode639_1, Language

    try:
        return Language.from_iso_code_639_1(IsoCode639_1.from_str(code.split("-")[0].lower()))
    except ValueError:
        return None


@cache
def _language_detector():
    """Built once per process; models load lazily on first use (~135 MB)."""
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_all_languages().build()


def sanity_problems(chunk: Chunk, language) -> list[Problem]:
    """Structural problems of one translated chunk (empty list if none).

    Only checks that hold for every target language: no length ratios,
    which differ per language and would need real translations to tune.
    """
    def problem(severity: str, kind: str, explanation: str, quote: str = "") -> Problem:
        return Problem(
            chunk_id=chunk.chunk_id, kind=kind, severity=severity,
            quote=quote, explanation=explanation,
        )

    translation = chunk.translation.strip()
    if not translation:
        return [problem("major", "structure", "The translation is empty.")]

    found: list[Problem] = []
    for marker in _LEAK_MARKERS:
        if marker in translation:
            found.append(problem(
                "major", "structure",
                f"Prompt text {marker!r} leaked into the translation; remove it.", marker,
            ))

    source_paragraphs = _paragraphs(chunk.text)
    if source_paragraphs >= 3 and _paragraphs(translation) == 1:
        found.append(problem(
            "major", "structure",
            f"The source has {source_paragraphs} paragraphs but the translation is one "
            "block; keep the blank lines between paragraphs.",
        ))

    source_headings = len(_HEADING.findall(chunk.text))
    target_headings = len(_HEADING.findall(translation))
    if source_headings != target_headings:
        found.append(problem(
            "minor", "structure",
            f"The source has {source_headings} heading line(s) starting with '#', the "
            f"translation {target_headings}; keep each heading as a heading.",
        ))

    prose = " ".join(_PARENTHESIZED.sub(" ", translation).split())
    if language is not None and len(prose) >= _MIN_CHARS_FOR_LANGUAGE:
        detected = _language_detector().detect_language_of(prose)
        if detected is not None and detected != language:
            found.append(problem(
                "major", "language",
                f"The translation reads as {detected.name.title()}, not "
                f"{language.name.title()} (possibly left untranslated).",
            ))
    return found


class SanityCheckNode(AsyncNode):
    """Empty output, leaked prompt text, lost paragraphs/headings, wrong language."""

    def __init__(self, profile: dict, *, check_language: bool = True) -> None:
        super().__init__()
        self.language = _target_language(str(profile["code"])) if check_language else None
        if check_language and self.language is None:
            logger.warning(
                "Language check off: lingua does not know the profile code {!r}", profile["code"]
            )

    async def prep_async(self, shared: dict) -> list[Chunk]:
        return shared[Store.CHUNKS]

    async def exec_async(self, chunks: list[Chunk]) -> list[Problem]:
        return [p for chunk in chunks for p in sanity_problems(chunk, self.language)]

    async def post_async(self, shared: dict, _, problems: list[Problem]) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.SANITY] = problems
        return "default"
