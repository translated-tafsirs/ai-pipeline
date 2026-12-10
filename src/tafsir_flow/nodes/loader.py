"""SourceLoader: read a QUL tafsir JSON (+ optional Quran script) via the
project's AyahCollection utility and build Passage documents."""

from __future__ import annotations

from pocketflow import Node

from tafsir_flow.documents import build_passages
from tafsir_flow.qul_tafsir import load_qul_quran_script, load_qul_tafsir
from tafsir_flow.settings import TafsirFlowSettings


class SourceLoaderNode(Node):
    def __init__(self, settings: TafsirFlowSettings):
        super().__init__()
        self.settings = settings

    def prep(self, shared):
        return None

    def exec(self, _prep_res):
        loader = self.settings.loader
        source_name = loader.source_name or loader.tafsir_path.stem
        collection = load_qul_tafsir(loader.tafsir_path, tafsir_name=source_name)
        verse_text: dict[str, str] = {}
        if loader.script_path is not None:
            collection = load_qul_quran_script(loader.script_path, collection=collection)
            verse_text = {
                ayah.key: (ayah.text or "")
                for ayah in collection
                if ayah.text
            }
        passages = build_passages(collection, source_name, verse_text)
        return {"collection": collection, "passages": passages, "source_name": source_name}

    def post(self, shared, _prep_res, exec_res):
        shared["collection"] = exec_res["collection"]
        shared["passages"] = exec_res["passages"]
        shared["source_name"] = exec_res["source_name"]
        return "default"
