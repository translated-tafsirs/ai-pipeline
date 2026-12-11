"""ReviewerNode: fix exactly the reported problems, nothing else.

ROLE      For every chunk that has problems, one revision call. The prompt
          says: keep everything that is already correct, keep glossary
          bindings, keep numbers — change only what the problems demand.
          Chunks without problems are never sent (cheap and safe).
READS     LAST_PROBLEMS, CHUNKS_BY_ID, GLOSSARY
WRITES    revised translations into chunks' translation field
          REVIEWER_ROUND (resume marker)
PROMPT    prompts/reviewer.prompt (free-text output, no response model)
DEGRADED  Echo mode returns the current translation unchanged.
LOOP      Always returns "recheck" -> back to the critic. The Aggregator
          owns the stopping rule, not this node.

RESUME    Skipped when REVIEWER_ROUND equals ITER: the marker is written
          in the same post that stores the revisions, and even a "nothing
          to fix" round is marked (the round was handled).
"""

from __future__ import annotations

from pocketflow import AsyncParallelBatchNode

from tafsir_flow.schemas import Chunk, Problem
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class ReviewerNode(AsyncParallelBatchNode):
    def __init__(self, llm: LLMService, prompts: PromptLibrary, profile: dict) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self._skipped = False  # set by prep when this round is already checkpointed

    async def prep_async(self, shared: dict) -> list[dict]:
        if shared.get(Store.REVIEWER_ROUND, -1) == shared.get(Store.ITER, 0):
            self._skipped = True
            return []
        by_id: dict[str, Chunk] = shared[Store.CHUNKS_BY_ID]
        problems: list[Problem] = shared[Store.LAST_PROBLEMS]
        per_chunk: dict[str, list[Problem]] = {}
        for problem in problems:
            per_chunk.setdefault(problem.chunk_id, []).append(problem)
        glossary = shared[Store.GLOSSARY]
        return [
            {
                "chunk_id": chunk_id,
                "chunk": by_id[chunk_id].as_prompt_dict(),
                "entry": {
                    "context_ref": by_id[chunk_id].context_ref,
                    "verses": by_id[chunk_id].verses,
                },
                "glossary": glossary,
                "problems": [p.model_dump() for p in chunk_problems],
            }
            for chunk_id, chunk_problems in per_chunk.items()
            if chunk_id in by_id
        ]

    async def exec_async(self, item: dict) -> tuple[str, str]:
        prompt, spec = self.prompts.render(
            "reviewer", profile=self.profile, glossary=item["glossary"],
            entry=item["entry"], chunk=item["chunk"], problems=item["problems"],
        )
        revised = await self.llm.complete(spec, prompt)
        return item["chunk_id"], revised

    async def post_async(self, shared: dict, _, results) -> str:
        if not self._skipped:
            by_id = shared[Store.CHUNKS_BY_ID]
            for chunk_id, revised in results:
                by_id[chunk_id].translation = revised
        # the round is handled either way — mark it so a resume skips it
        shared[Store.REVIEWER_ROUND] = shared.get(Store.ITER, 0)
        return "recheck"  # the aggregator decides whether this was the last round
