"""GlossaryNode: find the new terms per batch, then decide them for the book.

ROLE      1. FIND: group each passage's chunks into batches of up to
             ``glossary.batch_chars`` characters; one call per batch lists
             the batch's new terms (Arabic only). CAMeL Tools vets them
             (``vet_terms``).
          2. PLACES: the same term proposed by several batches is one
             candidate (``same_term``). For each, the code finds every
             place it occurs in the run's text, by lemma and vowel marks,
             and keeps the count and up to ``glossary.contexts`` places
             spread over the text.
          3. DECIDE: one call per ``glossary.decide_terms`` candidates gives
             each its translation from those places, with one translation
             per sense where the places show different senses (باب:
             "chapter" in a heading, "category" in من باب), or marks it as
             no term at all.
          New terms are added to the persistent glossary file, which is
          saved before translation starts, so every translation in the run
          uses the same, complete glossary.
READS     CHUNKS, SOURCE_NAME, the glossary file
WRITES    GLOSSARY (glossary.GlossaryFile), GLOSSARY_ADDED (int),
          the glossary file (<output>/glossary/<language>.json)
PROMPTS   prompts/glossary.prompt (FoundTerms),
          prompts/glossary_decide.prompt (TermDecisions)
DRY RUN   Echo mode finds no terms; the glossary file is still read and used.

KNOWN TERMS
    Each find call is shown the glossary entries that already occur in its
    batch ("do not list these"), so it spends its answer on new terms.
    That list is deliberately NOT part of the cache key (``key_text`` is
    the prompt rendered without it): otherwise every rerun would see a
    larger glossary, change every key, and pay for every batch again.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.glossary_file import GlossaryFile, same_term
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Chunk, FoundTerms, Sense, TermDecision, TermDecisions
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store
from tafsir_flow.term_match import TermIndex, is_noun_phrase, term_keys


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


def vet_terms(terms: list[str], text: str, where: str = "") -> list[str]:
    """The model's terms, checked with CAMeL Tools before they bind every
    passage of every book: dropped if not in ``text`` (by lemma: a term the
    model associates with the passage, or one in another form than the
    text's), or if not a noun phrase (verbs, relative pronouns and
    particles are never terms)."""
    found = TermIndex({str(i): t for i, t in enumerate(terms)}).find_all(text)
    kept: list[str] = []
    for i, term in enumerate(terms):
        if str(i) not in found:
            logger.info("Glossary {}: dropped {} (not in the text)", where, term)
        elif not is_noun_phrase(term):
            logger.info("Glossary {}: dropped {} (not a noun)", where, term)
        else:
            kept.append(term.strip())
    return kept


@dataclass
class Candidate:
    arabic: str
    count: int
    places: list[str]


def spread(items: list[str], k: int) -> list[str]:
    """Up to ``k`` of ``items``, evenly spaced from first to last."""
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]


def candidates(
    found: list[list[str]], glossary: GlossaryFile, texts: list[str], contexts: int
) -> list[Candidate]:
    """The new terms of all batches, one per term (the first spelling, in
    text order), each with where it occurs in ``texts``."""
    terms: list[str] = []
    keys: list[tuple] = []
    for batch in found:
        for term in batch:
            if glossary.find(term) is not None:
                continue
            term_key = term_keys(term)
            if any(same_term(term_key, k) for k in keys):
                continue
            terms.append(term)
            keys.append(term_key)
    # The glossary's terms are indexed too, so that a new term inside a
    # longer one (الحسن in الحسن البصري) is not shown there: the translator
    # gets the longer term in those places, never the shorter one.
    known = {f"g{key}": e.arabic for key, e in glossary.entries.items() if not e.ignore}
    index = TermIndex({str(i): t for i, t in enumerate(terms)} | known)
    places: dict[str, list[str]] = {str(i): [] for i in range(len(terms))}
    counts: Counter[str] = Counter()
    inside: set[str] = set()  # terms that occur inside a longer term
    for text in texts:
        for term_id, found_places in index.snippets(text).items():
            if term_id in places:
                places[term_id].extend(found_places)
        counts.update(index.counts(text))
        inside |= index.find_all(text)
    kept = []
    for i, t in enumerate(terms):
        if not counts[str(i)] and str(i) in inside:
            logger.info("Glossary: dropped {} (only inside longer terms)", t)
            continue
        found_places = spread(places[str(i)], contexts)
        kept.append(Candidate(arabic=t, count=counts[str(i)], places=found_places))
    return kept


def vet_decisions(
    decisions: list[TermDecision], group: list[Candidate], where: str = ""
) -> list[tuple[str, list[Sense]]]:
    """The decisions for the terms that were asked about (the asked
    spelling is kept), with glosses in parentheses cut from renderings:
    "prayer (ṣalāh)" becomes "prayer", since the translator uses them
    verbatim. A term marked as no term has no senses."""
    asked = [(c.arabic, term_keys(c.arabic)) for c in group]
    out: dict[str, list[Sense]] = {}
    for decision in decisions:
        keys = term_keys(decision.arabic)
        arabic = next((a for a, k in asked if a == decision.arabic.strip()), None) or next(
            (a for a, k in asked if same_term(keys, k)), None
        )
        if arabic is None or arabic in out:
            continue
        if not decision.is_term:
            logger.info("Glossary {}: {} is not a term", where, arabic)
            out[arabic] = []
            continue
        senses = []
        for sense in decision.senses:
            rendering = _PARENTHESES.sub("", sense.translation).strip() or sense.translation
            if rendering.strip():
                senses.append(Sense(translation=rendering.strip(), when=sense.when.strip()))
        out[arabic] = senses
    return [(arabic, out[arabic]) for arabic, _ in asked if arabic in out]


def drop_borrowed(
    terms: list[tuple[str, list[Sense]]], glossary: GlossaryFile
) -> list[tuple[str, list[Sense]]]:
    """Leave out senses a term borrowed from a longer term that contains it:
    الحسن decided as "al-Hasan al-Basri", which is how الحسن البصري is
    translated, says who the person is rather than what the text says, and
    would add the nisba to every bare al-Hasan. A term left with no sense
    has none, so the translator renders it as written."""
    longer = [(e.arabic, e.translations) for e in glossary.entries.values() if not e.ignore]
    longer += [(arabic, [s.translation for s in senses]) for arabic, senses in terms]
    out = []
    for arabic, senses in terms:
        index = TermIndex({"t": arabic})
        size = len(term_keys(arabic))
        taken = {
            t.casefold()
            for other, translations in longer
            if len(term_keys(other)) > size and index.find_all(other)
            for t in translations
        }
        kept = [s for s in senses if s.translation.casefold() not in taken]
        if len(kept) < len(senses):
            logger.info("Glossary: {} borrowed a longer term's translation", arabic)
        out.append((arabic, kept))
    return out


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
        for arabic, senses in fixed_senses(self.profile).items():
            glossary.add_term(arabic, senses, "profile")
        logger.info("Glossary {}: {} term(s) before this run", self.path, len(glossary))
        chunks = shared[Store.CHUNKS]
        batches = make_batches(chunks, self.settings.glossary.batch_chars)
        return {"glossary": glossary, "batches": batches, "texts": [c.text for c in chunks]}

    async def exec_async(self, prep: dict) -> list[tuple[str, list[Sense]]]:
        glossary: GlossaryFile = prep["glossary"]
        config = self.settings.glossary
        concurrency = self.settings.llm.max_concurrency
        if not config.enabled:
            logger.info("Glossary step skipped (glossary.enabled is false): no new terms")
            return []

        async def find(batch: Batch) -> list[str]:
            def render(known: list[str]) -> str:
                text, _ = self.prompts.render(
                    "glossary", profile=self.profile, source=self.source,
                    context_ref=batch.context_ref, known=known, text=batch.text,
                )
                return text

            spec = self.prompts.spec("glossary")
            known = list(glossary.relevant(batch.text))
            result = await self.llm.structured(
                spec, render(known), FoundTerms, key_text=render([]),
            )
            return vet_terms(result.terms, batch.text, batch.batch_id)

        found = await run_isolated(
            "glossary", prep["batches"], find, concurrency, describe=lambda b: b.batch_id
        )
        new = candidates(found, glossary, prep["texts"], config.contexts)
        groups = [new[i:i + config.decide_terms] for i in range(0, len(new), config.decide_terms)]

        async def decide(group: list[Candidate]) -> list[tuple[str, list[Sense]]]:
            prompt, spec = self.prompts.render(
                "glossary_decide", profile=self.profile, source=self.source, terms=group,
            )
            result = await self.llm.structured(spec, prompt, TermDecisions)
            return vet_decisions(result.terms, group, group[0].arabic)

        decided = await run_isolated(
            "glossary_decide", groups, decide, concurrency,
            describe=lambda g: f"{g[0].arabic}..{g[-1].arabic}",
        )
        return drop_borrowed([term for group in decided for term in group], glossary)

    async def post_async(self, shared: dict, prep: dict, terms) -> str:
        glossary: GlossaryFile = prep["glossary"]
        source = shared[Store.SOURCE_NAME]
        # A term decided to have no fixed translation is kept as ignored, so
        # that a later run (or a resumed one) does not ask about it again.
        added = sum(
            glossary.add_term(
                arabic, senses, source, ignore=not senses,
                note="" if senses else "no fixed translation (glossary step)",
            )
            for arabic, senses in terms
        )
        glossary.save(self.path)
        logger.info("Glossary {}: {} new term(s), {} in total", self.path, added, len(glossary))
        shared[Store.GLOSSARY] = glossary
        shared[Store.GLOSSARY_ADDED] = added
        shared[Store.GLOSSARY_PATH] = str(self.path)
        return "default"


def fixed_senses(profile: dict) -> dict[str, list[Sense]]:
    """The profile's ``fixed`` renderings: ``term: translation``, or
    ``term: [{translation, when}, ...]`` for a term with several senses."""
    out: dict[str, list[Sense]] = {}
    for arabic, value in (profile.get("fixed") or {}).items():
        if isinstance(value, str):
            out[arabic] = [Sense(translation=value)]
        else:
            out[arabic] = [Sense.model_validate(v) for v in value]
    return out
