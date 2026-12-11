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
          TARGET_TERMS_ROUNDS (target side: per-chunk extraction round)
JOURNAL   STEP_TERMS_SOURCE / STEP_TERMS_TARGET — one entry per chunk
PROMPT    none — encoder model, no LLM involved.
DEGRADED  When the gliner2 ML stack is missing, extraction returns []
          after one warning and the run continues glossary-less.

RESUME    Per chunk. The source side runs once: a chunk with terms is
          skipped (presence in SOURCE_TERMS). The target side must match
          the CURRENT translations, so each chunk carries its extraction
          round (TARGET_TERMS_ROUNDS): chunks extracted this round are
          skipped, stale ones re-extract. Journal entries carry the
          round, so replaying can never resurrect a previous round's
          terms.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pocketflow import AsyncParallelBatchNode
from tafsir_flow.checkpoint import STEP_TERMS_SOURCE, STEP_TERMS_TARGET, CheckpointService
from tafsir_flow.services.extraction import SOURCE_SCHEMA, TARGET_SCHEMA, TermExtractor
from tafsir_flow.store import Store

Side = Literal["source", "target"]


class TermNode(AsyncParallelBatchNode):
    def __init__(
        self,
        side: Side,
        *,
        repo: str,
        threshold: float,
        checkpointer: CheckpointService | None = None,
    ) -> None:
        super().__init__()
        self.side = side
        schema = SOURCE_SCHEMA if side == "source" else TARGET_SCHEMA
        self.extractor = TermExtractor(repo, threshold, schema)
        self.checkpointer = checkpointer
        self.journal_step = STEP_TERMS_SOURCE if side == "source" else STEP_TERMS_TARGET

    async def prep_async(self, shared: dict) -> list[dict]:
        terms = shared.get(
            Store.SOURCE_TERMS if self.side == "source" else Store.TARGET_TERMS, {}
        )
        rounds = shared.get(Store.TARGET_TERMS_ROUNDS, {})
        current = shared.get(Store.ITER, 0)
        items = []
        for chunk in shared[Store.CHUNKS]:
            if self.side == "source":
                if chunk.chunk_id in terms:
                    continue  # resume/journal replay: already extracted
            else:
                # target terms must match the CURRENT translations: a chunk
                # extracted this round is done; stale rounds re-extract
                if rounds.get(chunk.chunk_id) == current:
                    continue
            text = chunk.text if self.side == "source" else chunk.translation
            if text.strip():
                items.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "text": text,
                        # exec journals the round it worked at (target side)
                        "round": current,
                    }
                )
        return items

    async def exec_async(self, item: dict) -> dict:
        # GLiNER2 is CPU/GPU-bound: keep it off the event loop
        spans = await asyncio.to_thread(self.extractor.extract, item["text"])
        if self.checkpointer:
            payload: dict = {"terms": spans}
            if self.side == "target":
                payload["round"] = item["round"]
            await asyncio.to_thread(
                self.checkpointer.save_item, self.journal_step, item["chunk_id"], payload
            )
        return {"chunk_id": item["chunk_id"], "terms": spans}

    async def post_async(self, shared: dict, _, results) -> str:
        key = Store.SOURCE_TERMS if self.side == "source" else Store.TARGET_TERMS
        # MERGE, don't replace: journal-replayed chunks are already in the
        # dict and must survive
        bucket = shared.setdefault(key, {})
        bucket.update({res["chunk_id"]: res["terms"] for res in results})
        if self.side == "target":
            rounds = shared.setdefault(Store.TARGET_TERMS_ROUNDS, {})
            current = shared.get(Store.ITER, 0)
            for res in results:
                rounds[res["chunk_id"]] = current
        return "default"
