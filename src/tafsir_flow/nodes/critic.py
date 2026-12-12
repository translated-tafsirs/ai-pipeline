"""CriticNode: find concrete problems in each translated chunk.

ROLE      One critique call per chunk. The critic must quote the exact
          offending span; its problems are structured (kind/severity/
          quote/explanation/suggestion), which is what makes the review
          loop precise instead of "rewrite everything".
READS     CHUNKS (text + current translation), GLOSSARY
WRITES    PROBLEMS["critic"] (list[Problem], rebuilt each round)
          PROBLEMS_ROUND["critic"] (resume marker)
JOURNAL   STEP_CRITIC — one entry per critiqued chunk, round-tagged
PROMPT    prompts/critic.prompt (response: Critique)
DEGRADED  Echo mode returns an empty critique -> the loop ends after one
          round with zero problems (by design; see README).

RESUME    Per chunk: each Problem carries the round it was produced at
          (Problem.round), so the skip is "already critiqued THIS round".
          Stale critiques from earlier rounds are dropped when the
          bucket is rebuilt in post. A crash mid-node loses at most one
          critique, never the batch.
"""

from __future__ import annotations

import asyncio

from pocketflow import AsyncParallelBatchNode

from tafsir_flow.checkpoint import STEP_CRITIC, CheckpointService
from tafsir_flow.schemas import Critique, Problem
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class CriticNode(AsyncParallelBatchNode):
    journal_step = STEP_CRITIC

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
        rounds = shared.get(Store.PROBLEMS_ROUND, {})
        if rounds.get(Store.CRITIC) == current:
            self._skipped = True  # whole round checkpoint-complete
            return []
        # per chunk: skip what this round already critiqued (journal replay)
        critiqued = {
            p.chunk_id
            for p in shared.get(Store.PROBLEMS, {}).get(Store.CRITIC, [])
            if p.round == current
        }
        glossary = shared[Store.GLOSSARY]
        items = []
        for chunk in shared[Store.CHUNKS]:
            if not chunk.translation.strip() or chunk.chunk_id in critiqued:
                continue
            items.append(
                {
                    "entry": {"context_ref": chunk.context_ref, "verses": chunk.verses},
                    "chunk": chunk.as_prompt_dict(),
                    "glossary": glossary,
                    "chunk_id": chunk.chunk_id,
                    "round": current,
                }
            )
        return items

    async def exec_async(self, item: dict) -> list[Problem]:
        prompt, spec = self.prompts.render(
            "critic", profile=self.profile, glossary=item["glossary"],
            entry=item["entry"], chunk=item["chunk"],
        )
        critique = await self.llm.structured(spec, prompt, response_model=Critique)
        problems = [
            Problem(chunk_id=item["chunk_id"], round=item["round"], **draft.model_dump())
            for draft in critique.problems
        ]
        if self.checkpointer:
            # durable the moment it completes — survives a hard kill
            await asyncio.to_thread(
                self.checkpointer.save_item,
                self.journal_step, item["chunk_id"],
                {"round": item["round"], "problems": [p.model_dump() for p in problems]},
            )
        return problems

    async def post_async(self, shared: dict, _, results) -> str:
        if self._skipped:
            return "default"  # checkpoint already holds this round's critiques
        current = shared.get(Store.ITER, 0)
        problems = shared.setdefault(Store.PROBLEMS, {})
        # rebuild for the CURRENT round: journal-replayed critiques survive,
        # stale ones from earlier rounds are dropped
        kept = [p for p in problems.get(Store.CRITIC, []) if p.round == current]
        kept.extend(p for group in results for p in group)
        problems[Store.CRITIC] = kept
        shared.setdefault(Store.PROBLEMS_ROUND, {})[Store.CRITIC] = current
        return "default"
