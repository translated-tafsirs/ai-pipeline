"""CriticNode: find concrete problems in each translated chunk.

ROLE      One critique call per chunk. The critic must quote the exact
          offending span; its problems are structured (kind/severity/
          quote/explanation/suggestion), which is what makes the review
          loop precise instead of "rewrite everything".
READS     CHUNKS (text + current translation), GLOSSARY
WRITES    PROBLEMS["critic"] (list[Problem], rebuilt each round)
PROMPT    prompts/critic.prompt (response: Critique)
DRY RUN   Echo mode returns an empty critique -> the loop ends after one
          round with zero problems (by design; see README).

COST      The critic runs on every chunk each round, but a chunk the
          reviewer did not change has the same prompt as last round, so the
          result cache answers it for free: only revised chunks are
          critiqued again.
"""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.arabic import normalize_term
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.schemas import Chunk, Critique, Problem
from tafsir_flow.store import Store

_QUOTE_MARKS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def _fold(text: str) -> str:
    return " ".join(normalize_term(text).translate(_QUOTE_MARKS).split())


def quotes_translation(quote: str, translation: str) -> bool:
    """The critic must quote the span it objects to. A "problem" whose quote
    is empty or not in the translation is usually a note ("this is fine")
    written as a problem; sending it to the reviewer rewrites a good
    translation. Quote marks, case and spacing are ignored, and so is an
    ellipsis at either end."""
    quote = _fold(quote).strip(" .…\"'")
    return bool(quote) and quote in _fold(translation)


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
        return {"chunks": chunks}

    async def exec_async(self, prep: dict) -> list[list[Problem]]:
        # No glossary in the prompt: TerminologyCheckNode checks terms exactly,
        # and a critic shown a term list tends to "find" its terms in the text.
        async def critique(chunk: Chunk) -> list[Problem]:
            prompt, spec = self.prompts.render(
                "critic", profile=self.profile, source=self.source,
                entry={"context_ref": chunk.context_ref, "verses": chunk.verses},
                chunk=chunk.as_prompt_dict(),
            )
            result = await self.llm.structured(spec, prompt, Critique)
            kept = [d for d in result.problems if quotes_translation(d.quote, chunk.translation)]
            if len(kept) < len(result.problems):
                logger.info(
                    "Critic {}: dropped {} problem(s) without a quote from the translation",
                    chunk.chunk_id, len(result.problems) - len(kept),
                )
            return [Problem(chunk_id=chunk.chunk_id, **draft.model_dump()) for draft in kept]

        return await run_isolated(
            "critic", prep["chunks"], critique, self.concurrency,
            describe=lambda c: c.chunk_id,
        )

    async def post_async(self, shared: dict, _, results: list[list[Problem]]) -> str:
        shared.setdefault(Store.PROBLEMS, {})[Store.CRITIC] = [
            p for group in results for p in group
        ]
        return "default"
