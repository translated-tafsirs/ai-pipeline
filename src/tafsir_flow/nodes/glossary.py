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
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.schemas import Glossary, TermCandidates
from tafsir_flow.services.extraction import count_terms
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.settings import ExtractionConfig
from tafsir_flow.store import Store


class TermTranslatorNode(AsyncNode):
    def __init__(
        self, llm: LLMService, prompts: PromptLibrary, profile: dict, config: ExtractionConfig
    ) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self.config = config

    async def prep_async(self, shared: dict) -> TermCandidates | None:
        all_terms = [t for spans in shared[Store.SOURCE_TERMS].values() for t in spans]
        candidates = count_terms(all_terms, self.config.max_terms)
        if not candidates:
            return None
        context = shared[Store.CHUNKS]
        context_ref = f"{context[0].context_ref} – {context[-1].context_ref}" if context else ""
        return TermCandidates(context_ref=context_ref, candidates=candidates)

    async def exec_async(self, terms: TermCandidates | None) -> dict[str, str]:
        if terms is None:
            return {}
        prompt, spec = self.prompts.render(
            "term_translator", profile=self.profile, terms=terms
        )
        result = await self.llm.structured(spec, prompt, response_model=Glossary)
        return result.as_dict()

    async def post_async(self, shared: dict, _, glossary: dict[str, str]) -> str:
        shared[Store.GLOSSARY] = glossary
        return "default"
