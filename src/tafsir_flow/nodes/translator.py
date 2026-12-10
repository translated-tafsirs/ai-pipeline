"""Translator: batch translation of every chunk, with the glossary, language
profile, and the passage's Quran verses injected into each call."""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncParallelBatchNode

from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import response_model
from tafsir_flow.settings import TafsirFlowSettings


class TranslatorNode(AsyncParallelBatchNode):
    def __init__(self, settings: TafsirFlowSettings, llm, prompts: PromptLibrary):
        super().__init__(max_retries=2, wait=3)
        self.settings = settings
        self.llm = llm
        self.prompts = prompts

    async def prep_async(self, shared):
        glossary = shared.get("glossary") or {}
        profile = shared["profile"]
        passages_by_id = {p.passage_id: p for p in shared["passages"]}
        items = []
        for chunk in shared["chunks"]:
            passage = passages_by_id[chunk.passage_id]
            items.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk": chunk.as_prompt_dict(),
                    "entry": passage.as_prompt_dict(),
                    "glossary": glossary,
                    "profile": profile,  # same dict object reused across items
                }
            )
        return items

    async def exec_async(self, item):
        # Dry-run copy-through keeps the wiring demo clean and deterministic.
        if self.llm.echo:
            return item["chunk"]["text"]
        rendered = self.prompts.render(
            "translator",
            profile=item["profile"],
            glossary=item["glossary"],
            entry=item["entry"],
            chunk=item["chunk"],
        )
        spec = self.prompts.spec("translator")
        model_cls = response_model(spec.response_model)
        result = await self.llm.structured(
            spec.model,
            [{"role": "user", "content": rendered}],
            response_model=model_cls,
            temperature=spec.temperature,
        )
        return result.translation

    async def post_async(self, shared, items, exec_res):
        chunks_by_id = shared["chunks_by_id"]
        for item, translation in zip(items, exec_res, strict=True):
            chunks_by_id[item["chunk_id"]].translation = translation
        logger.info("Translated {} chunk(s)", len(exec_res))
        return "default"
