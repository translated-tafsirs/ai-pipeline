"""TermNode: the ONE extraction node, run on both sides of the pipeline.

This is the GLiNER2 collapse: instead of two bespoke extractor setups,
the same node class runs twice with a different ``side``:

* ``side="source"`` — extract terms from the Arabic chunk text, BEFORE
  translation; feeds the glossary builder.
* ``side="target"`` — extract terms from the translation, AFTER the
  critic; feeds the terminology coverage check (the extractor catches
  morphological variants that plain substring matching would miss).

ROLE      Zero-shot term extraction (GLiNER2) over every chunk.
READS     CHUNKS
WRITES    SOURCE_TERMS or TARGET_TERMS  (dict[chunk_id, list[str]])
PROMPT    none — encoder model, no LLM involved.
DEGRADED  When the gliner2 ML stack is missing, extraction returns []
          after one warning and the run continues glossary-less.

RESUME    The source side runs once: its marker is plain presence of
          SOURCE_TERMS. The target side re-runs whenever the translations
          changed (a review round rewrote chunks), so it carries a round
          marker (TARGET_TERMS_ROUND) compared against ITER.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pocketflow import AsyncParallelBatchNode

from tafsir_flow.services.extraction import SOURCE_SCHEMA, TARGET_SCHEMA, TermExtractor
from tafsir_flow.store import Store

Side = Literal["source", "target"]


class TermNode(AsyncParallelBatchNode):
    def __init__(self, side: Side, *, repo: str, threshold: float) -> None:
        super().__init__()
        self.side = side
        schema = SOURCE_SCHEMA if side == "source" else TARGET_SCHEMA
        self.extractor = TermExtractor(repo, threshold, schema)
        self._skipped = False  # set by prep when the checkpoint already covers this side

    async def prep_async(self, shared: dict) -> list[dict]:
        if self.side == "source":
            done = Store.SOURCE_TERMS in shared
        else:
            # target terms must match the CURRENT translations, so the round
            # marker — not mere presence — decides the skip
            done = shared.get(Store.TARGET_TERMS_ROUND, -1) == shared.get(Store.ITER, 0)
        if done:
            self._skipped = True
            return []
        items = []
        for chunk in shared[Store.CHUNKS]:
            text = chunk.text if self.side == "source" else chunk.translation
            if text.strip():
                items.append({"chunk_id": chunk.chunk_id, "text": text})
        return items

    async def exec_async(self, item: dict) -> dict:
        # GLiNER2 is CPU/GPU-bound: keep it off the event loop
        spans = await asyncio.to_thread(self.extractor.extract, item["text"])
        return {"chunk_id": item["chunk_id"], "terms": spans}

    async def post_async(self, shared: dict, _, results) -> str:
        if self._skipped:
            return "default"  # checkpoint already holds this side's terms
        key = Store.SOURCE_TERMS if self.side == "source" else Store.TARGET_TERMS
        shared[key] = {res["chunk_id"]: res["terms"] for res in results}
        if self.side == "target":
            shared[Store.TARGET_TERMS_ROUND] = shared.get(Store.ITER, 0)
        return "default"
