"""CriticNode: find concrete problems in each translated chunk.

ROLE      One critique call per chunk. The critic must quote the exact
          offending span; its problems are structured (kind/severity/
          quote/explanation/suggestion), which is what makes the review
          loop precise instead of "rewrite everything".
READS     CHUNKS (text + current translation), GLOSSARY
WRITES    PROBLEMS["critic"] (list[Problem], rebuilt each round)
PROMPT    prompts/critic.prompt (response: Critique)
DEGRADED  Echo mode returns an empty critique -> the loop ends after one
          round with zero problems (by design; see README).

COST      The critic runs on every chunk each round, but a chunk the
          reviewer did not change has the same prompt as last round, so the
          result cache answers it for free: only revised chunks are
          critiqued again.
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.glossary import GlossaryFile
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.schemas import Chunk, Critique, Problem
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class CriticNode(AsyncNode):
    def __init__(
        self, llm, prompts: PromptLibrary, profile: dict, source: dict, concurrency: int
    ) -> None:
        super().__init__()
        self.llm = llm
        self.prompts = prompts
        self.profile = profile
        self.source = source
        self.concurrency = concurrency

    async def prep_async(self, shared: dict) -> dict:
        chunks = [c for c in shared[Store.CHUNKS] if c.translation.strip()]
        return {"chunks": chunks, "glossary": shared[Store.GLOSSARY]}

    async def exec_async(self, prep: dict) -> list[list[Problem]]:
        glossary: GlossaryFile = prep["glossary"]

        async def critique(chunk: Chunk) -> list[Problem]:
            prompt, spec = self.prompts.render(
                "critic", profile=self.profile, source=self.source,
                glossary=glossary.relevant(chunk.text),
                entry={"context_ref": chunk.context_ref, "verses": chunk.verses},
                chunk=chunk.as_prompt_dict(),
            )
            result = await self.llm.structured(spec, prompt, Critique)
            return [
                Problem(chunk_id=chunk.chunk_id, **draft.model_dump())
                for draft in result.problems
            ]

        return await run_isolated(
            "critic", prep["chunks"], critique, self.concurrency,
            describe=lambda c: c.chunk_id,
        )

    async def post_async(self, shared: dict, _, results: list[list[Problem]]) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.CRITIC] = [
            p for group in results for p in group
        ]
        return "default"
