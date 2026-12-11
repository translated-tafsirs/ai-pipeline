"""ChunkerNode: passages -> chunks that fit the LLM budget.

ROLE      Split each passage with the chunking service (Chonkie, Arabic-
          aware rules) and stamp every chunk with its passage context
          (verse reference + Quran text) so downstream prompts are
          self-contained.
READS     PASSAGES
WRITES    CHUNKS, CHUNKS_BY_ID
DEGRADED  none — chunking is pure code (chonkie, or character fallback).

RESUME    Skipped when CHUNKS is already in the restored store (presence
          is the marker — chunking runs once and is deterministic).
"""

from __future__ import annotations

import asyncio

from pocketflow import AsyncParallelBatchNode

from tafsir_flow.schemas import Chunk, Passage
from tafsir_flow.services.chunking import DocumentChunker
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store


class ChunkerNode(AsyncParallelBatchNode):
    def __init__(self, settings: TafsirFlowSettings) -> None:
        super().__init__()
        self.chunker = DocumentChunker(settings.chunker)
        self._skipped = False  # set by prep when the checkpoint already has chunks

    async def prep_async(self, shared: dict) -> list[Passage]:
        if shared.get(Store.CHUNKS):
            self._skipped = True
            return []
        return shared[Store.PASSAGES]

    async def exec_async(self, passage: Passage) -> list[Chunk]:
        # regex splitting is CPU-bound: keep it off the event loop
        pieces = await asyncio.to_thread(self.chunker.split, passage.text)
        chunks: list[Chunk] = []
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{passage.passage_id}#c{i}",
                    passage_id=passage.passage_id,
                    index=i,
                    text=piece,
                    # every prompt shows the verses this passage comments on
                    context_ref=passage.context_ref,
                    verses=passage.verses,
                )
            )
        return chunks

    async def post_async(self, shared: dict, _, chunks_per_passage) -> str:
        if self._skipped:
            return "default"  # checkpoint already holds CHUNKS / CHUNKS_BY_ID
        chunks = [chunk for group in chunks_per_passage for chunk in group]
        shared[Store.CHUNKS] = chunks
        shared[Store.CHUNKS_BY_ID] = {chunk.chunk_id: chunk for chunk in chunks}
        return "default"
