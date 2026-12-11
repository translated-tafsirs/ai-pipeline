"""NumberSourceNode: snapshot the source's numeric facts before translating.

ROLE      For every chunk, record which verse references and numbers the
          Arabic contains. Pure code — this is the "expected" side of the
          later comparison; the translation side is computed at check time.
READS     CHUNKS
WRITES    SOURCE_NUMBERS (dict[chunk_id, NumberFacts])
DEGRADED  none — regexes only.

RESUME    Skipped when every chunk id already has a snapshot (the source
          text never changes within a run, so presence is the marker).
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.numbers import NumberFacts
from tafsir_flow.schemas import Chunk
from tafsir_flow.store import Store


class NumberSourceNode(AsyncNode):
    async def prep_async(self, shared: dict) -> list[Chunk] | None:
        chunks: list[Chunk] = shared[Store.CHUNKS]
        snapshot = shared.get(Store.SOURCE_NUMBERS, {})
        if all(chunk.chunk_id in snapshot for chunk in chunks):
            return None  # resume: every chunk's facts are checkpointed
        return chunks

    async def exec_async(self, chunks: list[Chunk] | None) -> list[tuple[str, NumberFacts]] | None:
        if chunks is None:
            return None
        # plain regexes over all chunks in one go — too small to parallelize
        return [(chunk.chunk_id, NumberFacts.from_text(chunk.text)) for chunk in chunks]

    async def post_async(self, shared: dict, _, results) -> str:
        if results is None:  # resume skip
            return "default"
        shared[Store.SOURCE_NUMBERS] = dict(results)
        return "default"
