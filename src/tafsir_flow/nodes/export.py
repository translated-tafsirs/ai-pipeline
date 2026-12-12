"""ExporterNode: translated chunks -> QUL grouped JSON + run report.

ROLE      Re-attach every chunk translation to its passage and write the
          result through the vendored QUL exporter — a true round trip:
          what goes in as QUL grouped JSON comes out as QUL grouped JSON,
          same ranges, same group keys, under a new source name. Also
          writes ``run_report.json`` summarizing the run (counts, review
          rounds, problems, degraded flags) so no run is ever a black box.
READS     COLLECTION, PASSAGES, CHUNKS_BY_ID, ITER, LAST_PROBLEMS,
          ITERATION_PROBLEMS, GLOSSARY*, SOURCE_NAME
WRITES    output/<translated_source_name>.json, output/run_report.json,
          RUN_REPORT
DEGRADED  none — export always runs; the report records echo mode.

The report's ``llm`` section shows, per step, how many results came from
the cache and how many LLM calls were actually made in this run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.documents import join_translation
from tafsir_flow.qul_tafsir import AyahCollection
from tafsir_flow.schemas import Chunk, Passage
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store


@dataclass
class RunSummary:
    """Everything the run report states about one run."""

    source_name: str
    translated_source_name: str
    passages: int
    chunks: int
    review_rounds: int
    problems_total: int
    problems_overflow: int
    glossary_terms: int
    glossary_terms_added: int
    glossary_file: str
    llm_echo: bool
    llm: dict = field(default_factory=dict)  # step -> {llm_calls, cache_hits}
    output_file: str = ""


class ExporterNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings, llm) -> None:
        super().__init__()
        self.settings = settings
        self.llm = llm

    async def prep_async(self, shared: dict) -> dict:
        summary = RunSummary(
            source_name=shared[Store.SOURCE_NAME],
            translated_source_name=self.settings.output.translated_source_name,
            passages=len(shared[Store.PASSAGES]),
            chunks=len(shared[Store.CHUNKS_BY_ID]),
            review_rounds=shared.get(Store.ITER, 0),
            problems_total=len(shared.get(Store.LAST_PROBLEMS, [])),
            problems_overflow=len(shared.get(Store.ITERATION_PROBLEMS, [])),
            glossary_terms=len(shared[Store.GLOSSARY]),
            glossary_terms_added=shared.get(Store.GLOSSARY_ADDED, 0),
            glossary_file=shared.get(Store.GLOSSARY_PATH, ""),
            llm_echo=self.llm.echo,
            llm=self.llm.stats(),
        )
        return {
            "summary": summary,
            "collection": shared[Store.COLLECTION],
            "passages": shared[Store.PASSAGES],
            "chunks_by_id": shared[Store.CHUNKS_BY_ID],
        }

    async def exec_async(self, prep: dict) -> tuple[RunSummary, dict]:
        summary: RunSummary = prep["summary"]

        # --- rebuild a QUL collection holding only the translation ---------
        translated = AyahCollection()
        source: AyahCollection = prep["collection"]
        chunks_by_id: dict[str, Chunk] = prep["chunks_by_id"]
        passages: list[Passage] = prep["passages"]
        by_passage: dict[str, list[Chunk]] = {}
        for chunk in chunks_by_id.values():
            by_passage.setdefault(chunk.passage_id, []).append(chunk)
        for passage in passages:
            chunks = by_passage.get(passage.passage_id, [])
            translated.add_tafsir(
                summary.translated_source_name,
                join_translation(chunks),
                list(passage.ayah_keys),
                group_key=passage.group_key,
            )
            # carry the Quran verse text over so the export matches the input
            for key in passage.ayah_keys:
                translated[key].text = source[key].text

        # --- write translation + report ------------------------------------
        out_dir = self.settings.output.dir
        out_dir.mkdir(parents=True, exist_ok=True)
        path = translated.export_qul_tafsir_json(
            summary.translated_source_name,
            out_dir / f"{summary.translated_source_name}.json",
        )
        summary.output_file = str(path)
        report = asdict(summary)
        (out_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Exported {} | report: {}", path, out_dir / "run_report.json")
        return summary, report

    async def post_async(self, shared: dict, _, exec_res) -> str:
        shared[Store.RUN_REPORT] = exec_res[1]
        return "default"
