"""TranslatorNode: Arabic chunk -> glossary-first translation.

ROLE      Translate every chunk. The prompt carries the language profile,
          the run-wide glossary (must be used verbatim), and the Quran
          verses the passage comments on — so each call is self-contained.
READS     CHUNKS, GLOSSARY
WRITES    chunks' translation field (via CHUNKS_BY_ID)
JOURNAL   STEP_TRANSLATOR — one entry per completed chunk
PROMPT    prompts/translator.prompt (response: TafsirTranslation)
DEGRADED  In echo mode the "translation" is the source text itself;
          number checks still work, critique is skipped.

RESUME    Per chunk, the most expensive step in the pipeline: chunks with
          a translation are filtered out of prep — including translations
          restored from a checkpoint OR replayed from the journal (see
          checkpoint.replay_into). A crash mid-node loses at most one
          chunk's LLM call, never the batch.
"""

from __future__ import annotations

import asyncio

from pocketflow import AsyncParallelBatchNode
from tafsir_flow.checkpoint import STEP_TRANSLATOR, CheckpointService
from tafsir_flow.schemas import TafsirTranslation
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.store import Store


class TranslatorNode(AsyncParallelBatchNode):
    journal_step = STEP_TRANSLATOR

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

    async def prep_async(self, shared: dict) -> list[dict]:
        glossary = shared[Store.GLOSSARY]
        items = []
        for chunk in shared[Store.CHUNKS]:
            if chunk.translation.strip():
                continue  # resume/journal replay: this chunk is already translated
            items.append(
                {
                    # "entry" = verse context for the prompt; "chunk" = the texts
                    "entry": {"context_ref": chunk.context_ref, "verses": chunk.verses},
                    "chunk": chunk.as_prompt_dict(),
                    "glossary": glossary,
                    "chunk_id": chunk.chunk_id,
                }
            )
        return items

    async def exec_async(self, item: dict) -> tuple[str, str]:
        prompt, spec = self.prompts.render(
            "translator", profile=self.profile, glossary=item["glossary"],
            entry=item["entry"], chunk=item["chunk"],
        )
        result = await self.llm.structured(spec, prompt, response_model=TafsirTranslation)
        if self.checkpointer:
            # durable the moment it completes — survives a hard kill
            await asyncio.to_thread(
                self.checkpointer.save_item,
                self.journal_step, item["chunk_id"], {"translation": result.translation},
            )
        return item["chunk_id"], result.translation

    async def post_async(self, shared: dict, _, results) -> str:
        by_id = shared[Store.CHUNKS_BY_ID]
        for chunk_id, translation in results:
            by_id[chunk_id].translation = translation
        return "default"
