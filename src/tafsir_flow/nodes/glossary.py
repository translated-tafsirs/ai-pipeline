"""TermTranslatorNode: extracted terms -> one run-wide glossary.

ROLE      Collect every term found on the source side, rank by frequency,
          and make ONE LLM call that fixes the canonical translation of
          each term. That glossary is then injected into the translator,
          critic, and reviewer prompts — this is what keeps "Mūsā" from
          becoming "Musa" halfway through the book.
READS     SOURCE_TERMS, CHUNKS (for the run's overall context ref)
WRITES    GLOSSARY (dict[str, str], arabic -> translation)
PROMPT    prompts/term_translator.prompt
DEGRADED  No extracted terms (no ML stack, or empty source) -> no LLM
          call at all; glossary is empty and the run continues.

RESUME    Skipped when GLOSSARY is already in the restored store (the
          glossary is built once per run). ``prep`` distinguishes three
          cases with sentinels: "skip" (resume), None (nothing to gloss),
          or the candidates — so a resumed run can never clobber the
          restored glossary with an empty echo-path result.
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.schemas import Glossary, TermCandidates
from tafsir_flow.services.extraction import count_terms
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.settings import ExtractionConfig
from tafsir_flow.store import Store

_SKIP = "skip"  # prep sentinel: resumed run, glossary already restored


class TermTranslatorNode(AsyncNode):
    def __init__(
        self, llm: LLMService, prompts: PromptLibrary, profile: dict, config: ExtractionConfig
    ) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self.config = config

    async def prep_async(self, shared: dict) -> TermCandidates | str | None:
        if Store.GLOSSARY in shared:
            return _SKIP
        all_terms = [t for spans in shared[Store.SOURCE_TERMS].values() for t in spans]
        candidates = count_terms(all_terms, self.config.max_terms)
        if not candidates:
            return None
        context = shared[Store.CHUNKS]
        context_ref = f"{context[0].context_ref} – {context[-1].context_ref}" if context else ""
        return TermCandidates(context_ref=context_ref, candidates=candidates)

    async def exec_async(self, terms: TermCandidates | str | None) -> dict[str, str] | None:
        if terms == _SKIP:
            return None
        if terms is None:
            return {}
        prompt, spec = self.prompts.render(
            "term_translator", profile=self.profile, terms=terms
        )
        result = await self.llm.structured(spec, prompt, response_model=Glossary)
        return result.as_dict()

    async def post_async(self, shared: dict, _, glossary: dict[str, str] | None) -> str:
        if glossary is None:  # resume skip: keep the restored glossary untouched
            return "default"
        shared[Store.GLOSSARY] = glossary
        return "default"
