"""Reviewer: fix the aggregated problems in the affected chunks only, then
send the flow back to the Critic ('recheck') for verification."""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncParallelBatchNode

from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.settings import TafsirFlowSettings


class ReviewerNode(AsyncParallelBatchNode):
    def __init__(self, settings: TafsirFlowSettings, llm, prompts: PromptLibrary):
        super().__init__(max_retries=2, wait=3)
        self.settings = settings
        self.llm = llm
        self.prompts = prompts

    async def prep_async(self, shared):
        problems = shared.get("last_problems") or []
        by_chunk: dict[str, list] = {}
        for problem in problems:
            by_chunk.setdefault(problem.chunk_id, []).append(problem)
        glossary = shared.get("glossary") or {}
        profile = shared["profile"]
        chunks_by_id = shared["chunks_by_id"]
        passages_by_id = {p.passage_id: p for p in shared["passages"]}

        items = []
        for chunk_id, chunk_problems in by_chunk.items():
            chunk = chunks_by_id[chunk_id]
            passage = passages_by_id[chunk.passage_id]
            items.append(
                {
                    "chunk_id": chunk_id,
                    "chunk": chunk.as_prompt_dict(),
                    "entry": passage.as_prompt_dict(),
                    "glossary": glossary,
                    "profile": profile,
                    "problems": [p.model_dump() for p in chunk_problems],
                }
            )
        return items

    async def exec_async(self, item):
        if self.llm.echo:
            return item["chunk"]["translation"]  # dry-run: keep text, prove wiring
        rendered = self.prompts.render(
            "reviewer",
            profile=item["profile"],
            glossary=item["glossary"],
            entry=item["entry"],
            chunk=item["chunk"],
            problems=item["problems"],
        )
        spec = self.prompts.spec("reviewer")
        return await self.llm.complete(
            spec.model,
            [{"role": "user", "content": rendered}],
            temperature=spec.temperature,
        )

    async def post_async(self, shared, items, exec_res):
        chunks_by_id = shared["chunks_by_id"]
        for item, fixed in zip(items, exec_res, strict=True):
            if fixed and fixed.strip():
                chunks_by_id[item["chunk_id"]].translation = fixed.strip()
        shared["iter"] = shared.get("iter", 0) + 1
        logger.info(
            "Reviewer revised {} chunk(s); iteration {} -> recheck",
            len(exec_res), shared["iter"],
        )
        return "recheck"
