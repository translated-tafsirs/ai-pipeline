"""TermTranslator: one LLM call that turns source-side term candidates into
the canonical glossary used by translator, critic, and reviewer alike."""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Glossary
from tafsir_flow.settings import TafsirFlowSettings


class TermTranslatorNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings, llm, prompts: PromptLibrary):
        super().__init__(max_retries=2, wait=2)
        self.settings = settings
        self.llm = llm
        self.prompts = prompts

    async def prep_async(self, shared):
        candidates = shared.get("term_candidates") or {}
        max_terms = self.settings.terms.max_terms
        ranked = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))[:max_terms]
        passages = shared.get("passages") or []
        return {
            "context_ref": passages[0].context_ref if passages else "",
            "candidates": [{"term": term, "count": count} for term, count in ranked],
            "profile": shared["profile"],
        }

    async def exec_async(self, prep_res):
        if not prep_res["candidates"]:
            logger.info("No term candidates; glossary skipped.")
            return Glossary()
        rendered = self.prompts.render(
            "term_translator", profile=prep_res["profile"], terms=prep_res
        )
        spec = self.prompts.spec("term_translator")
        return await self.llm.structured(
            spec.model,
            [{"role": "user", "content": rendered}],
            response_model=Glossary,
            temperature=spec.temperature,
        )

    async def post_async(self, shared, _prep_res, exec_res):
        glossary = exec_res.as_dict()
        shared["glossary"] = glossary
        logger.info("Glossary locked: {} term(s)", len(glossary))
        return "default"
