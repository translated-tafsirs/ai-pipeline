"""TranslatorNode: Arabic chunk -> glossary-first translation.

ROLE      Translate every chunk. The prompt carries the language profile,
          the glossary entries that occur in this chunk (to be used
          verbatim), and the Quran verses the passage comments on — so each
          call is self-contained.
READS     CHUNKS, GLOSSARY
WRITES    chunks' translation field
PROMPT    prompts/translator.prompt (response: TafsirTranslation)
DEGRADED  In echo mode the "translation" is the source text itself.

RESUME    Nothing to do here: the result cache (cache.py) answers every
          chunk whose prompt is unchanged. A chunk is re-translated only
          when its own inputs change — its text, its glossary entries, the
          prompt, the profile, or the model.
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.glossary import GlossaryFile
from tafsir_flow.nodes._batch import run_isolated
from tafsir_flow.schemas import Chunk, TafsirTranslation
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class TranslatorNode(AsyncNode):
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
        return {"chunks": shared[Store.CHUNKS], "glossary": shared[Store.GLOSSARY]}

    async def exec_async(self, prep: dict) -> list[TafsirTranslation]:
        glossary: GlossaryFile = prep["glossary"]

        async def translate(chunk: Chunk) -> TafsirTranslation:
            prompt, spec = self.prompts.render(
                "translator", profile=self.profile, source=self.source,
                glossary=glossary.relevant(chunk.text),
                entry={"context_ref": chunk.context_ref, "verses": chunk.verses},
                chunk=chunk.as_prompt_dict(),
            )
            return await self.llm.structured(spec, prompt, TafsirTranslation)

        return await run_isolated(
            "translator", prep["chunks"], translate, self.concurrency,
            describe=lambda c: c.chunk_id,
        )

    async def post_async(
        self, shared: dict, prep: dict, results: list[TafsirTranslation]
    ) -> str:
        for chunk, result in zip(prep["chunks"], results, strict=True):
            chunk.translation = result.translation
            chunk.uncertainties = list(result.uncertainties)
        return "default"
