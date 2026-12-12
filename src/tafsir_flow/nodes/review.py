"""ReviewerNode: fix exactly the reported problems, nothing else.

ROLE      For every chunk that has problems, one revision call. The prompt
          says: keep everything that is already correct, keep glossary
          bindings, keep numbers — change only what the problems demand.
          Chunks without problems are never sent (cheap and safe).
READS     LAST_PROBLEMS, CHUNKS_BY_ID, GLOSSARY
WRITES    revised translations into chunks' translation field
PROMPT    prompts/reviewer.prompt (free-text output, no response model)
DRY RUN   Echo mode returns the current translation unchanged.
LOOP      Always returns "recheck" -> back to the critic. The Aggregator
          owns the stopping rule, not this node.

An empty revision is treated as a failure, never written over a
translation (it would silently drop the chunk from every later check).
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.glossary_file import GlossaryFile
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Chunk, Problem
from tafsir_flow.store import Store


class EmptyRevision(ValueError):
    """The reviewer returned no text."""


class ReviewerNode(AsyncNode):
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
        by_id: dict[str, Chunk] = shared[Store.CHUNKS_BY_ID]
        per_chunk: dict[str, list[Problem]] = {}
        for problem in shared[Store.LAST_PROBLEMS]:
            if problem.chunk_id in by_id:
                per_chunk.setdefault(problem.chunk_id, []).append(problem)
        # a chunk is rewritten only for a major problem (its minor ones ride along)
        work = [
            (by_id[chunk_id], problems) for chunk_id, problems in per_chunk.items()
            if any(p.severity == "major" for p in problems)
        ]
        return {"work": work, "glossary": shared[Store.GLOSSARY]}

    async def exec_async(self, prep: dict) -> list[str]:
        glossary: GlossaryFile = prep["glossary"]

        async def revise(item: tuple[Chunk, list[Problem]]) -> str:
            chunk, problems = item
            prompt, spec = self.prompts.render(
                "reviewer", profile=self.profile, source=self.source,
                glossary=glossary.relevant(chunk.text),
                entry={"context_ref": chunk.context_ref, "verses": chunk.verses},
                chunk=chunk.as_prompt_dict(),
                problems=[p.model_dump() for p in problems],
            )
            revised = (await self.llm.complete(spec, prompt)).strip()
            if not revised:
                raise EmptyRevision("the reviewer returned an empty translation")
            return revised

        return await run_isolated(
            "reviewer", prep["work"], revise, self.concurrency,
            describe=lambda item: item[0].chunk_id,
        )

    async def post_async(self, shared: dict, prep: dict, revisions: list[str]) -> str:
        for (chunk, _), revised in zip(prep["work"], revisions, strict=True):
            chunk.translation = revised
        return "recheck"  # the aggregator decides whether this was the last round
