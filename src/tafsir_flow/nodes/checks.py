"""Deterministic checks on the translated text (no LLM).

Two nodes, one file — they run back-to-back after the critic:

* TerminologyCheckNode — did every glossary term that occurs in the Arabic
  actually make it into the translation? A term counts as covered when
  EITHER its canonical translation appears verbatim (normalized substring)
  OR the GLiNER2 target-side extractor found the span (catches
  morphological variants like "Mūsā" vs "Musa").
* NumbersCheckNode — do verse references and numbers in the translation
  match the source snapshot exactly (multiset comparison)?

ROLE      Verification against the source snapshot.
READS     CHUNKS, GLOSSARY, SOURCE_TERMS, TARGET_TERMS, SOURCE_NUMBERS
WRITES    PROBLEMS["terminology"] / PROBLEMS["numbers"]
          PROBLEMS_ROUND[bucket] (resume markers)
DEGRADED  Without the ML stack the target terms are [] and the check
          falls back to pure substring matching.

RESUME    Both nodes run every round, so each compares its round marker
          (PROBLEMS_ROUND[bucket]) against ITER.
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.arabic import contains_term
from tafsir_flow.numbers import NumberFacts, compare_numbers
from tafsir_flow.schemas import Chunk, Problem
from tafsir_flow.store import Store

_MAX_PROBLEMS_PER_NODE = 200  # safety valve; report shows the cap was hit


class TerminologyCheckNode(AsyncNode):
    async def prep_async(self, shared: dict) -> dict | None:
        if shared.get(Store.PROBLEMS_ROUND, {}).get(Store.TERMINOLOGY) \
                == shared.get(Store.ITER, 0):
            return None  # resume: this round's check is checkpoint-complete
        return {
            "chunks": shared[Store.CHUNKS],
            "glossary": shared[Store.GLOSSARY],
            "source_terms": shared[Store.SOURCE_TERMS],
            "target_terms": shared[Store.TARGET_TERMS],
        }

    async def exec_async(self, prep: dict | None) -> list[Problem] | None:
        if prep is None:
            return None
        problems: list[Problem] = []
        glossary: dict[str, str] = prep["glossary"]
        target_terms: dict[str, list[str]] = prep["target_terms"]
        for chunk in prep["chunks"]:
            found_spans = target_terms.get(chunk.chunk_id, [])
            for arabic_term, translation in glossary.items():
                if not contains_term(chunk.text, arabic_term):
                    continue  # term not in this chunk's Arabic — skip
                if self._covered(translation, chunk.translation, found_spans):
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
                if len(problems) >= _MAX_PROBLEMS_PER_NODE:
                    return problems
        return problems

    @staticmethod
    def _covered(translation: str, chunk_translation: str, found_spans: list[str]) -> bool:
        """Covered = exact normalized match OR extractor found the span."""
        if contains_term(chunk_translation, translation):
            return True
        return any(
            contains_term(span, translation) or contains_term(translation, span)
            for span in found_spans
        )

    async def post_async(self, shared: dict, _, problems: list[Problem] | None) -> str:
        if problems is None:  # resume skip
            return "default"
        shared.setdefault(Store.PROBLEMS, {})[Store.TERMINOLOGY] = problems
        shared.setdefault(Store.PROBLEMS_ROUND, {})[Store.TERMINOLOGY] = shared.get(Store.ITER, 0)
        return "default"


class NumbersCheckNode(AsyncNode):
    async def prep_async(self, shared: dict) -> list[tuple[Chunk, NumberFacts]] | None:
        if shared.get(Store.PROBLEMS_ROUND, {}).get(Store.NUMBERS) \
                == shared.get(Store.ITER, 0):
            return None  # resume: this round's check is checkpoint-complete
        source_numbers: dict[str, NumberFacts] = shared[Store.SOURCE_NUMBERS]
        return [
            (chunk, source_numbers.get(chunk.chunk_id, NumberFacts()))
            for chunk in shared[Store.CHUNKS]
            if chunk.translation.strip()
        ]

    async def exec_async(
        self, items: list[tuple[Chunk, NumberFacts]] | None
    ) -> list[list[Problem]] | None:
        if items is None:
            return None
        # pure multiset comparison per chunk — one flat pass, no dispatch
        results = []
        for chunk, source_facts in items:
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
        if results is None:  # resume skip
            return "default"
        shared.setdefault(Store.PROBLEMS, {})[Store.NUMBERS] = [
            p for group in results for p in group
        ]
        shared.setdefault(Store.PROBLEMS_ROUND, {})[Store.NUMBERS] = shared.get(Store.ITER, 0)
        return "default"
