"""SourceLoaderNode: QUL JSON files -> shared store.

ROLE      Load the tafsir (and optionally the Quran script) through the
          vendored QUL utility, then build clean Passage documents.
READS     (nothing — entry point)
WRITES    COLLECTION, SOURCE_NAME, PASSAGES
DEGRADED  none — always runs; script file is optional by design.
"""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.documents import build_passages
from tafsir_flow.qul_tafsir import AyahCollection
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store


class SourceLoaderNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings) -> None:
        super().__init__()
        self.settings = settings

    async def prep_async(self, shared: dict) -> None:
        return None  # configuration is fixed at construction time

    async def exec_async(self, _: None) -> tuple[AyahCollection, str]:
        cfg = self.settings.loader
        collection = AyahCollection().add_tafsir_from_qul_json(cfg.tafsir_path)
        if cfg.script_path:
            collection.add_quran_script_from_qul_json(cfg.script_path)
        source_name = cfg.source_name or cfg.tafsir_path.stem
        return collection, source_name

    async def post_async(self, shared: dict, _, exec_res) -> str:
        collection, source_name = exec_res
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
