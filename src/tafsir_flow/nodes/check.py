"""Deterministic checks on the translated text (no LLM).

Three nodes, one file — they run back-to-back after the critic:

* TerminologyCheckNode — did every glossary term that occurs in the Arabic
  actually make it into the translation? A term counts as covered when its
  canonical translation appears in the translation (normalized substring:
  case, diacritics and spacing are ignored).
* NumbersCheckNode — do verse references and numbers in the translation
  match the source exactly (multiset comparison)?
* SanityCheckNode — is the translation non-empty, free of leaked prompt
  text, and still split into paragraphs and headings?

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
DRY RUN   The terminology check is off (the echo translation is Arabic).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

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


def senses_used(translation: str, entry) -> list[str]:
    """The entry's translations that occur in ``translation``."""
    return [t for t in entry.translations if contains_term(translation, t)]


def _departure_recorded(chunk, glossary, entry) -> bool:
    """Whether the translator recorded an uncertainty about this very term:
    one whose Arabic contains it and whose reason or alternatives name a
    glossary translation it departs from. An uncertainty about another word
    of the same phrase does not excuse the term."""
    for u in chunk.uncertainties:
        if entry.arabic not in glossary.relevant(u.arabic):
            continue
        said = " ".join([u.reason, *u.alternatives])
        if any(contains_term(said, t) for t in entry.translations):
            return True
    return False


# Vowel marks, Quranic signs and tatweel: skipped when matching a phrase.
_MARK_CHARS = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640"
_MARK_RE = re.compile(f"[{_MARK_CHARS}]")
_ARABIC_RE = re.compile("[\u0621-\u064a]")


def without_phrases(text: str, phrases) -> str:
    """``text`` with each of ``phrases`` removed, whatever vowel marks
    either is written with (a ligature such as ﷺ too)."""
    for phrase in phrases:
        text = text.replace(phrase, " ")
        phrase = unicodedata.normalize("NFKC", phrase)
        letters = [ch for ch in phrase if not _MARK_RE.fullmatch(ch) and not ch.isspace()]
        if not letters or not _ARABIC_RE.search(phrase):
            continue
        marks = f"[{_MARK_CHARS}]*"
        pattern = (marks + r"\s*").join(re.escape(ch) for ch in letters) + marks
        text = re.sub(pattern, " ", text)
    return text


class TerminologyCheckNode(AsyncNode):
    def __init__(self, *, enabled: bool = True, honorifics=()) -> None:
        """``enabled=False`` in a dry run: the echo "translation" is the
        Arabic, so every fixed rendering (Allah, ...) would be reported.
        ``honorifics``: the profile's Arabic honorific phrases, which have
        their own rendering ((s.a.v.)), so a term inside one (الله in صلى
        الله عليه وسلم) is not looked for in the translation."""
        super().__init__()
        self.enabled = enabled
        self.honorifics = tuple(honorifics)

    async def prep_async(self, shared: dict) -> dict:
        return {"chunks": shared[Store.CHUNKS], "glossary": shared[Store.GLOSSARY]}

    async def exec_async(self, prep: dict) -> list[Problem]:
        problems: list[Problem] = []
        glossary: GlossaryFile = prep["glossary"]
        if not self.enabled:
            return problems
        for chunk in prep["chunks"]:
            if not chunk.translation.strip():
                continue
            for entry in glossary.occurring(without_phrases(chunk.text, self.honorifics)):
                if senses_used(chunk.translation, entry):
                    continue  # any sense will do; the translator picks
                if _departure_recorded(chunk, glossary, entry):
                    continue  # translated by its sense here on purpose: the reviewer decides
                shown = " or ".join(f"'{t}'" for t in entry.translations)
                problems.append(
                    Problem(
                        chunk_id=chunk.chunk_id,
                        kind="terminology",
                        severity="major",
                        quote=entry.translations[0],
                        explanation=(
                            f"Glossary binds '{entry.arabic}' to {shown}, "
                            f"but the translation does not use it here."
                        ),
                        suggestion=f"Use {shown} for '{entry.arabic}'.",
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
# An italic word with its meaning in parentheses: *gışâve* (perde). The
# profiles forbid parentheses after words; a folio mark like (fol. 4) has
# digits and is left alone.
_PARENTHESIZED_GLOSS = re.compile(r"\*[^*\n]+\*\s*\((?=[^()\d\n]*\))[^()\n]{1,60}\)")


def _paragraphs(text: str) -> int:
    return sum(1 for block in _PARAGRAPH_SPLIT.split(text.strip()) if block.strip())


def sanity_problems(chunk: Chunk) -> list[Problem]:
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

    glosses = [m.group(0) for m in _PARENTHESIZED_GLOSS.finditer(translation)]
    if glosses:
        found.append(problem(
            "major", "style",
            "A word is followed by its meaning in parentheses ("
            + "; ".join(glosses[:3])
            + "); write the meaning in the sentence instead, without parentheses.",
            glosses[0],
        ))

    source_headings = len(_HEADING.findall(chunk.text))
    target_headings = len(_HEADING.findall(translation))
    if source_headings != target_headings:
        found.append(problem(
            "minor", "structure",
            f"The source has {source_headings} heading line(s) starting with '#', the "
            f"translation {target_headings}; keep each heading as a heading.",
        ))

    return found


class SanityCheckNode(AsyncNode):
    """Empty output, leaked prompt text, lost paragraphs or headings."""

    async def prep_async(self, shared: dict) -> list[Chunk]:
        return shared[Store.CHUNKS]

    async def exec_async(self, chunks: list[Chunk]) -> list[Problem]:
        return [p for chunk in chunks for p in sanity_problems(chunk)]

    async def post_async(self, shared: dict, _, problems: list[Problem]) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.SANITY] = problems
        return "default"
