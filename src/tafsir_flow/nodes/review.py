"""ReviewerNode: fix exactly the reported problems, nothing else.

ROLE      For every chunk that has problems, one revision call. The prompt
          says: keep everything that is already correct, keep glossary
          bindings, keep numbers — change only what the problems demand.
          Chunks without problems are never sent (cheap and safe).
READS     LAST_PROBLEMS, CHUNKS_BY_ID, GLOSSARY
WRITES    revised translations into chunks' translation field
          chunks' review_round (per-chunk resume stamp)
          REVIEWER_ROUND (round marker)
JOURNAL   STEP_REVIEWER — one entry per revised chunk, round-tagged
PROMPT    prompts/reviewer.prompt (free-text output, no response model)
DEGRADED  Echo mode returns the current translation unchanged.
LOOP      Always returns "recheck" -> back to the critic. The Aggregator
          owns the stopping rule, not this node.

RESUME    Per chunk: a chunk whose translation was rewritten this round
          (chunk.review_round == ITER, set in post or by journal replay)
          is skipped. The round marker marks the whole round handled —
          even a "nothing to fix" round.
"""

from __future__ import annotations

import asyncio

from pocketflow import AsyncParallelBatchNode
from tafsir_flow.checkpoint import STEP_REVIEWER, CheckpointService
from tafsir_flow.schemas import Chunk, Problem
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class ReviewerNode(AsyncParallelBatchNode):
    journal_step = STEP_REVIEWER

    def __init__(
        self,
        llm: LLMService,
        prompts: PromptLibrary,
        profile: dict,
        checkpointer: CheckpointService | None = None,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self.checkpointer = checkpointer
        self._skipped = False  # set by prep when this round is already checkpointed

    async def prep_async(self, shared: dict) -> list[dict]:
        current = shared.get(Store.ITER, 0)
        if shared.get(Store.REVIEWER_ROUND, -1) == current:
            self._skipped = True  # whole round checkpoint-complete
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
                "round": current,
                "chunk": by_id[chunk_id].as_prompt_dict(),
                "entry": {
                    "context_ref": by_id[chunk_id].context_ref,
                    "verses": by_id[chunk_id].verses,
                },
                "glossary": glossary,
                "problems": [p.model_dump() for p in chunk_problems],
            }
            for chunk_id, chunk_problems in per_chunk.items()
            # per chunk: skip what this round already revised (journal replay)
            if chunk_id in by_id and by_id[chunk_id].review_round != current
        ]

    async def exec_async(self, item: dict) -> tuple[str, int, str]:
        prompt, spec = self.prompts.render(
            "reviewer", profile=self.profile, glossary=item["glossary"],
            entry=item["entry"], chunk=item["chunk"], problems=item["problems"],
        )
        revised = await self.llm.complete(spec, prompt)
        if self.checkpointer:
            await asyncio.to_thread(
                self.checkpointer.save_item,
                self.journal_step, item["chunk_id"],
                {"round": item["round"], "translation": revised},
            )
        return item["chunk_id"], item["round"], revised

    async def post_async(self, shared: dict, _, results) -> str:
        by_id = shared[Store.CHUNKS_BY_ID]
        for chunk_id, round_no, revised in results:
            by_id[chunk_id].translation = revised
            by_id[chunk_id].review_round = round_no
        # the round is handled either way — mark it so a resume skips it
        shared[Store.REVIEWER_ROUND] = shared.get(Store.ITER, 0)
        return "recheck"  # the aggregator decides whether this was the last round
