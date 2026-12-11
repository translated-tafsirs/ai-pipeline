"""SourceLoaderNode: QUL JSON files -> shared store.

ROLE      Load the tafsir (and optionally the Quran script) through the
          vendored QUL utility, then build clean Passage documents.
READS     (nothing — entry point)
WRITES    COLLECTION, SOURCE_NAME, PASSAGES
DEGRADED  none — always runs; script file is optional by design.

RESUME    On a resumed run everything except COLLECTION is already in the
          checkpoint (the vendored QUL object is not serialized — it is
          rebuilt from disk here, which is a plain JSON read). Three paths:
          fresh load, collection-only rebuild, full skip.
"""

from __future__ import annotations

from typing import Literal

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.documents import build_passages
from tafsir_flow.qul_tafsir import AyahCollection
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store

# prep tells exec which of the three paths to take
LoadMode = Literal["full", "collection_only", "skip"]


class SourceLoaderNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings) -> None:
        super().__init__()
        self.settings = settings

    async def prep_async(self, shared: dict) -> LoadMode:
        if Store.PASSAGES in shared:
            # resumed run: passages (and everything downstream) are restored;
            # only the QUL collection may still be missing (not serialized)
            if Store.COLLECTION in shared:
                return "skip"
            return "collection_only"
        return "full"

    def _load_collection(self) -> AyahCollection:
        cfg = self.settings.loader
        collection = AyahCollection().add_tafsir_from_qul_json(cfg.tafsir_path)
        if cfg.script_path:
            collection.add_quran_script_from_qul_json(cfg.script_path)
        return collection

    async def exec_async(self, mode: LoadMode) -> tuple[AyahCollection, str] | None:
        if mode == "skip":
            return None
        cfg = self.settings.loader
        source_name = cfg.source_name or cfg.tafsir_path.stem
        return self._load_collection(), source_name

    async def post_async(self, shared: dict, _, exec_res) -> str:
        if exec_res is None:  # "skip": store is complete from the checkpoint
            return "default"
        collection, source_name = exec_res
        if Store.PASSAGES in shared:
            # "collection_only": passages were restored, just re-attach the QUL object
            shared[Store.COLLECTION] = collection
            return "default"
        passages = build_passages(
            collection,
            source_name,
            strip_html_enabled=self.settings.hygiene.strip_html,
        )
        limit = self.settings.loader.limit
        if limit is not None:
            passages = passages[:limit]
            logger.info("Limit active: processing only the first {} passages", limit)
        shared[Store.COLLECTION] = collection
        shared[Store.SOURCE_NAME] = source_name
        shared[Store.PASSAGES] = passages
        return "default"  # single successor
