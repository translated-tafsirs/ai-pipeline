"""Critic: LLM finds concrete problems per chunk (structured Critique output)."""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncParallelBatchNode

from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Critique, Problem, response_model
from tafsir_flow.settings import TafsirFlowSettings


class CriticNode(AsyncParallelBatchNode):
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
            if not chunk.translation:
                continue  # nothing translated yet; nothing to critique
            passage = passages_by_id[chunk.passage_id]
            items.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk": chunk.as_prompt_dict(),
                    "entry": passage.as_prompt_dict(),
                    "glossary": glossary,
                    "profile": profile,
                }
            )
        return items

    async def exec_async(self, item):
        if self.llm.echo:
            return []  # clean critique in dry-run mode
        rendered = self.prompts.render(
            "critic",
            profile=item["profile"],
            glossary=item["glossary"],
            entry=item["entry"],
            chunk=item["chunk"],
        )
        spec = self.prompts.spec("critic")
        model_cls = response_model(spec.response_model)
        critique: Critique = await self.llm.structured(
            spec.model,
            [{"role": "user", "content": rendered}],
            response_model=model_cls,
            temperature=spec.temperature,
        )
        return [
            Problem(chunk_id=item["chunk_id"], **problem.model_dump())
            for problem in critique.problems
        ]

    async def post_async(self, shared, _items, exec_res):
        problems = [problem for per_chunk in exec_res for problem in per_chunk]
        shared.setdefault("problems", {})["critic"] = problems
        logger.info("Critic found {} problem(s)", len(problems))
        return "default"
