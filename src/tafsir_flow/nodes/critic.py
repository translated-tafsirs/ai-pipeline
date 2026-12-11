"""CriticNode: find concrete problems in each translated chunk.

ROLE      One critique call per chunk. The critic must quote the exact
          offending span; its problems are structured (kind/severity/
          quote/explanation/suggestion), which is what makes the review
          loop precise instead of "rewrite everything".
READS     CHUNKS (text + current translation), GLOSSARY
WRITES    PROBLEMS["critic"] (list[Problem], OVERWRITTEN each round)
          PROBLEMS_ROUND["critic"] (resume marker)
PROMPT    prompts/critic.prompt (response: Critique)
DEGRADED  Echo mode returns an empty critique -> the loop ends after one
          round with zero problems (by design; see README).

RESUME    The critic runs EVERY round (its bucket is overwritten each
          time), so the skip compares its round marker against ITER:
          equal = this round's critique is checkpoint-complete.
"""

from __future__ import annotations

from pocketflow import AsyncParallelBatchNode

from tafsir_flow.schemas import Critique, Problem
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class CriticNode(AsyncParallelBatchNode):
    def __init__(self, llm: LLMService, prompts: PromptLibrary, profile: dict) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self._skipped = False  # set by prep when this round is already checkpointed

    async def prep_async(self, shared: dict) -> list[dict]:
        rounds = shared.get(Store.PROBLEMS_ROUND, {})
        if rounds.get(Store.CRITIC) == shared.get(Store.ITER, 0):
            self._skipped = True
            return []
        glossary = shared[Store.GLOSSARY]
        items = []
        for chunk in shared[Store.CHUNKS]:
            if chunk.translation.strip():
                items.append(
                    {
                        "entry": {"context_ref": chunk.context_ref, "verses": chunk.verses},
                        "chunk": chunk.as_prompt_dict(),
                        "glossary": glossary,
                        "chunk_id": chunk.chunk_id,
                    }
                )
        return items

    async def exec_async(self, item: dict) -> list[Problem]:
        prompt, spec = self.prompts.render(
            "critic", profile=self.profile, glossary=item["glossary"],
            entry=item["entry"], chunk=item["chunk"],
        )
        critique = await self.llm.structured(spec, prompt, response_model=Critique)
        return [Problem(chunk_id=item["chunk_id"], **draft.model_dump())
                for draft in critique.problems]

    async def post_async(self, shared: dict, _, results) -> str:
        if self._skipped:
            return "default"  # checkpoint already holds this round's critiques
        # OVERWRITE, not extend: after a reviewer round this must reflect
        # the CURRENT translations, not accumulate stale problems.
        shared.setdefault(Store.PROBLEMS, {})[Store.CRITIC] = [
            p for group in results for p in group
        ]
        shared.setdefault(Store.PROBLEMS_ROUND, {})[Store.CRITIC] = shared.get(Store.ITER, 0)
        return "default"
