"""Exporter: reassemble chunk translations per passage and write them back in
QUL's own grouped JSON format (same group_key / ayah_keys as the source), plus
a run report (glossary, problems, iterations)."""

from __future__ import annotations

import json
import time

from loguru import logger
from pocketflow import Node

from tafsir_flow.settings import TafsirFlowSettings


class ExporterNode(Node):
    def __init__(self, settings: TafsirFlowSettings):
        super().__init__()
        self.settings = settings

    def prep(self, shared):
        return {
            "collection": shared["collection"],
            "passages": shared["passages"],
            "chunks": shared["chunks"],
            "source_name": shared["source_name"],
            "glossary": shared.get("glossary") or {},
            "problems": [p.model_dump() for p in (shared.get("last_problems") or [])],
            "iterations": shared.get("iter", 0),
            "echo": shared.get("echo", False),
            "profile_code": shared.get("profile_code", "en"),
        }

    def exec(self, prep):
        collection = prep["collection"]
        new_source = self.settings.output.translated_source_name

        chunks_by_passage: dict[str, list] = {}
        for chunk in prep["chunks"]:
            chunks_by_passage.setdefault(chunk.passage_id, []).append(chunk)

        written: dict[str, dict] = {}
        for passage in prep["passages"]:
            parts = sorted(chunks_by_passage.get(passage.passage_id, []), key=lambda c: c.index)
            translation = "\n\n".join((chunk.translation or "").strip() for chunk in parts)
            if not translation:
                logger.warning("Passage {} has no translation; skipped.", passage.passage_id)
                continue
            # Round-trip through the user's utility: same group/range semantics.
            collection.add_tafsir(
                new_source,
                translation,
                list(passage.ayah_keys),
                group_key=passage.group_key,
            )
            written[passage.passage_id] = {
                "context_ref": passage.context_ref,
                "chunks": len(parts),
            }

        out_dir = self.settings.output.dir
        out_dir.mkdir(parents=True, exist_ok=True)
        tafsir_path = out_dir / f"{new_source}.json"
        collection.export_qul_tafsir_json(new_source, tafsir_path)

        report_path = out_dir / "run_report.json"
        report = {
            "source_name": prep["source_name"],
            "translated_source_name": new_source,
            "profile": prep["profile_code"],
            "echo_mode": prep["echo"],
            "passages": written,
            "glossary": prep["glossary"],
            "unresolved_problems": prep["problems"],
            "iterations": prep["iterations"],
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"tafsir_path": tafsir_path, "report_path": report_path}

    def post(self, shared, _prep, exec_res):
        shared["outputs"] = {
            "tafsir_json": str(exec_res["tafsir_path"]),
            "run_report": str(exec_res["report_path"]),
        }
        logger.info("Exported: {} (+ report)", exec_res["tafsir_path"])
        return "default"
