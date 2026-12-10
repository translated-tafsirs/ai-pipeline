"""Extractor nodes: GLiNER term extraction (source and target side) and the
regex-based NumberExtractor (pure functions, no ML).

TermExtractorNode declares LABELS as a ClassVar — the base pattern from the
project design: every extractor subclass carries its own label taxonomy.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.arabic import (
    compare_number_profiles,
    contains_term,
    extract_number_profile,
    normalize_for_match,
)
from tafsir_flow.gliner_runtime import ModelUnavailable, predict_labels
from tafsir_flow.schemas import Problem
from tafsir_flow.settings import TafsirFlowSettings


class TermExtractorNode(AsyncNode):
    """Zero-shot extraction of the LABELS taxonomy with GLiNER.

    side="source": feeds the glossary (TermTranslator consumes candidates).
    side="target": extracts on the translation AND checks glossary coverage.
    """

    LABELS: ClassVar[tuple[str, ...]] = (
        "theological concept",
        "religious term",
        "scholar name",
        "proper name",
        "place name",
        "book title",
    )

    def __init__(self, settings: TafsirFlowSettings, side: str):
        super().__init__()
        if side not in ("source", "target"):
            raise ValueError("side must be 'source' or 'target'")
        self.settings = settings
        self.side = side

    async def prep_async(self, shared):
        chunks = shared["chunks"]
        if self.side == "source":
            return [chunk.text for chunk in chunks]
        return [chunk.translation for chunk in chunks]

    async def exec_async(self, texts):
        model_name = (
            self.settings.gliner.source_model
            if self.side == "source"
            else self.settings.gliner.target_model
        )
        try:
            return await asyncio.to_thread(
                predict_labels,
                texts,
                list(self.LABELS),
                model_name,
                self.settings.gliner.threshold,
                self.settings.gliner.max_chars_per_pass,
            )
        except ModelUnavailable as exc:
            logger.warning("Term extraction degraded ({}): {}", self.side, exc)
            return [[] for _ in texts]

    async def post_async(self, shared, texts, exec_res):
        chunks = shared["chunks"]
        entities_by_chunk = {
            chunk.chunk_id: ents for chunk, ents in zip(chunks, exec_res, strict=True)
        }
        shared.setdefault("problems", {})

        if self.side == "source":
            shared["source_terms"] = {
                chunk_id: [e["text"] for e in ents] for chunk_id, ents in entities_by_chunk.items()
            }
            candidates: dict[str, int] = {}
            for terms in shared["source_terms"].values():
                for term in terms:
                    candidates[term] = candidates.get(term, 0) + 1
            shared["term_candidates"] = candidates
            logger.info("Source terms: {} unique candidate(s)", len(candidates))
            return "default"

        shared["target_terms"] = entities_by_chunk
        shared["problems"]["terminology"] = self._coverage_problems(shared, chunks)
        return "default"

    def _coverage_problems(self, shared, chunks) -> list[Problem]:
        """Flag glossary pairs whose Arabic term occurs in a source chunk but
        whose agreed translation is absent from the corresponding translation."""
        glossary: dict[str, str] = shared.get("glossary") or {}
        if not glossary:
            return []
        source_terms = shared.get("source_terms") or {}
        problems: list[Problem] = []
        for chunk in chunks:
            chunk_source_terms = set(source_terms.get(chunk.chunk_id, []))
            for arabic, translation in glossary.items():
                appears_in_chunk = arabic in chunk_source_terms or (
                    normalize_for_match(arabic) in normalize_for_match(chunk.text)
                )
                if not appears_in_chunk:
                    continue
                if not contains_term(chunk.translation, translation):
                    problems.append(
                        Problem(
                            chunk_id=chunk.chunk_id,
                            kind="terminology",
                            severity="major",
                            quote=translation,
                            explanation=(
                                f"Glossary binds Arabic '{arabic}' to '{translation}', "
                                "but the agreed term is missing from this translation."
                            ),
                            suggestion=f"Use '{translation}' for '{arabic}'.",
                        )
                    )
        logger.info("Terminology coverage: {} problem(s)", len(problems))
        return problems


class NumberExtractorNode(AsyncNode):
    """Pure-Python number verification: verse references + digit runs.

    side="source": builds the baseline NumberProfile per chunk.
    side="target": compares the translation against the baseline and emits
    number/reference problems.
    """

    def __init__(self, settings: TafsirFlowSettings, side: str):
        super().__init__()
        if side not in ("source", "target"):
            raise ValueError("side must be 'source' or 'target'")
        self.settings = settings
        self.side = side

    async def prep_async(self, shared):
        return shared["chunks"]

    async def exec_async(self, chunks):
        def build():
            return {
                chunk.chunk_id: extract_number_profile(
                    chunk.text if self.side == "source" else chunk.translation
                )
                for chunk in chunks
            }

        return await asyncio.to_thread(build)

    async def post_async(self, shared, _chunks, exec_res):
        shared.setdefault("problems", {})
        if self.side == "source":
            shared["source_numbers"] = exec_res
            total = sum(profile.total for profile in exec_res.values())
            logger.info("Source numbers baseline: {} item(s)", total)
            return "default"

        source_profiles = shared.get("source_numbers") or {}
        problems: list[Problem] = []
        for chunk_id, profile in exec_res.items():
            baseline = source_profiles.get(chunk_id)
            if baseline is None:
                continue
            diff = compare_number_profiles(baseline, profile)
            for note in diff.describe():
                problems.append(
                    Problem(
                        chunk_id=chunk_id,
                        kind="reference" if "verse reference" in note else "number",
                        severity="major",
                        quote=note,
                        explanation=f"Numeric content changed in translation: {note}.",
                        suggestion="Restore the exact number/verse reference from the source.",
                    )
                )
        shared["problems"]["numbers"] = problems
        logger.info("Number verification: {} problem(s)", len(problems))
        return "default"
