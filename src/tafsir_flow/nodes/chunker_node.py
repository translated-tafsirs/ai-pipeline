"""ChunkerNode: split each passage into LLM-sized chunks via SmartChunker."""

from __future__ import annotations

from pocketflow import Node

from tafsir_flow.documents import chunk_passages
from tafsir_flow.settings import TafsirFlowSettings


class ChunkerNode(Node):
    def __init__(self, settings: TafsirFlowSettings, splitter):
        super().__init__()
        self.settings = settings
        self.splitter = splitter

    def prep(self, shared):
        return shared["passages"]

    def exec(self, passages):
        return chunk_passages(passages, self.splitter)

    def post(self, shared, _prep_res, exec_res):
        shared["chunks"] = exec_res
        shared["chunks_by_id"] = {chunk.chunk_id: chunk for chunk in exec_res}
        return "default"
