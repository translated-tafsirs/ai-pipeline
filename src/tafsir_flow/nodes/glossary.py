"""GlossaryNode: find AND translate the terms in one LLM call per batch.

ROLE      Group each passage's chunks into batches of up to
          ``glossary.batch_chars`` characters. For each batch, one call
          returns the batch's significant terms with their canonical
          translation. New terms are added to the persistent glossary file,
          which is saved before translation starts — so every translation
          in the run uses the same, complete glossary.
READS     CHUNKS, SOURCE_NAME, the glossary file
WRITES    GLOSSARY (glossary.GlossaryFile), GLOSSARY_ADDED (int),
          the glossary file (<output>/glossary/<language>.json)
PROMPT    prompts/glossary.prompt (response: Glossary)
DRY RUN   Echo mode finds no terms; the glossary file is still read and used.

KNOWN TERMS
    Each call is shown the glossary entries that already occur in its
    batch ("do not return these"), so it spends its answer on new terms.
    That list is deliberately NOT part of the cache key (``key_text`` is
    the prompt rendered without it): otherwise every rerun would see a
    larger glossary, change every key, and pay for every batch again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.glossary_file import GlossaryFile
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Chunk, Glossary, TermPair
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store
from tafsir_flow.term_match import TermIndex, is_noun_phrase


@dataclass
class Batch:
    batch_id: str          # "<first chunk_id>..<last chunk_id>"
    context_ref: str
    text: str


def make_batches(chunks: list[Chunk], batch_chars: int) -> list[Batch]:
    """Consecutive chunks of the SAME passage, up to ``batch_chars`` each."""
    batches: list[Batch] = []
    current: list[Chunk] = []

    def flush() -> None:
        if current:
            batches.append(Batch(
                batch_id=f"{current[0].chunk_id}..{current[-1].chunk_id}",
                context_ref=current[0].context_ref,
                text="\n\n".join(c.text for c in current),
            ))
            current.clear()

    for chunk in chunks:
        size = sum(len(c.text) for c in current) + len(chunk.text)
        if current and (chunk.passage_id != current[0].passage_id or size > batch_chars):
            flush()
        current.append(chunk)
    flush()
    return batches


_PARENTHESES = re.compile(r"\s*\([^()]*\)")


def vet_terms(terms: list[TermPair], text: str, where: str = "") -> list[TermPair]:
    """The model's terms, checked with CAMeL Tools before they bind every
    passage of every book:

    * dropped if not in ``text`` (by lemma): a term the model associates
      with the passage, or one in another form than the text's;
    * dropped if not a noun phrase: verbs (آمنوا), relative pronouns
      (الذين) and particles are never terms;
    * a gloss in parentheses is cut from the rendering: "prayer (ṣalāh)"
      becomes "prayer", since the translator uses renderings verbatim.
    """
    found = TermIndex({str(i): t.arabic for i, t in enumerate(terms)}).find_all(text)
    kept: list[TermPair] = []
    for i, term in enumerate(terms):
        if str(i) not in found:
            logger.info("Glossary {}: dropped {} (not in the text)", where, term.arabic)
        elif not is_noun_phrase(term.arabic):
            logger.info("Glossary {}: dropped {} (not a noun)", where, term.arabic)
        else:
            rendering = _PARENTHESES.sub("", term.translation).strip()
            kept.append(term.model_copy(update={"translation": rendering or term.translation}))
    return kept


class GlossaryNode(AsyncNode):
    def __init__(
        self, llm, prompts: PromptLibrary, profile: dict, source: dict,
        settings: TafsirFlowSettings
    ) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self.source = source
        self.settings = settings
        self.path = settings.glossary_path(profile["code"])

    async def prep_async(self, shared: dict) -> dict:
        glossary = GlossaryFile.load(self.path, self.profile["code"])
        # The profile's fixed renderings join the glossary like any term, so a
        # prompt sees one only where its word occurs. An entry already in the
        # file (e.g. edited by a reviewer) is kept as it is.
        fixed = self.profile["fixed"] or {}
        glossary.add([TermPair(arabic=a, translation=t) for a, t in fixed.items()], "profile")
        logger.info("Glossary {}: {} term(s) before this run", self.path, len(glossary))
        batches = make_batches(shared[Store.CHUNKS], self.settings.glossary.batch_chars)
        return {"glossary": glossary, "batches": batches}

    async def exec_async(self, prep: dict) -> list[list[TermPair]]:
        glossary: GlossaryFile = prep["glossary"]

        async def extract(batch: Batch) -> list[TermPair]:
            def render(known: dict[str, str]) -> str:
                text, _ = self.prompts.render(
                    "glossary", profile=self.profile, source=self.source,
                    context_ref=batch.context_ref, known=known, text=batch.text,
                )
                return text

            spec = self.prompts.spec("glossary")
            result = await self.llm.structured(
                spec, render(glossary.relevant(batch.text)), Glossary, key_text=render({}),
            )
            return vet_terms(result.terms, batch.text, batch.batch_id)

        return await run_isolated(
            "glossary", prep["batches"], extract,
            self.settings.llm.max_concurrency, describe=lambda b: b.batch_id,
        )

    async def post_async(self, shared: dict, prep: dict, results) -> str:
        glossary: GlossaryFile = prep["glossary"]
        added = 0
        for terms in results:  # batch (text) order: the earlier batch wins a tie
            added += glossary.add(terms, source=shared[Store.SOURCE_NAME])
        glossary.save(self.path)
        logger.info("Glossary {}: {} new term(s), {} in total", self.path, added, len(glossary))
        shared[Store.GLOSSARY] = glossary
        shared[Store.GLOSSARY_ADDED] = added
        shared[Store.GLOSSARY_PATH] = str(self.path)
        return "default"
