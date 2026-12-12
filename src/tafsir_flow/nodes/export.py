"""ExporterNode: translated chunks -> QUL grouped JSON + run report.

ROLE      Re-attach every chunk translation to its passage and write the
          result through the vendored QUL exporter — a true round trip:
          what goes in as QUL grouped JSON comes out as QUL grouped JSON,
          same ranges, same group keys, under a new source name. Also
          writes ``run_report.json`` summarizing the run (counts, review
          rounds, problems, degraded flags) so no run is ever a black box,
          and ``<translated_source_name>_review.json`` listing the passages
          a person should check: a translator uncertainty, or a major
          problem still open after the last review round.
READS     COLLECTION, PASSAGES, CHUNKS_BY_ID, ITER, LAST_PROBLEMS,
          GLOSSARY*, SOURCE_NAME
WRITES    output/<translated_source_name>.json, output/<...>_review.json,
          output/run_report.json, RUN_REPORT

The report's ``llm`` section shows, per step, how many results came from
the cache and how many LLM calls were actually made in this run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.nodes.check import senses_used
from tafsir_flow.passages import join_translation
from tafsir_flow.qul_tafsir import AyahCollection
from tafsir_flow.schemas import Chunk, Passage, Problem
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store

# Version of the <name>_review.json format (read by the review server).
# Raise it when an existing field changes meaning or is removed; adding a
# field keeps the version.
REVIEW_FORMAT_VERSION = 1


@dataclass
class RunSummary:
    """Everything the run report states about one run."""

    source_name: str
    translated_source_name: str
    passages: int
    chunks: int
    review_rounds: int
    problems_open: int
    passages_needing_review: int
    glossary_terms: int
    glossary_terms_added: int
    glossary_file: str
    llm_echo: bool
    llm: dict = field(default_factory=dict)  # step -> {llm_calls, cache_hits}
    output_file: str = ""
    review_file: str = ""


class ExporterNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings, llm, language: str) -> None:
        super().__init__()
        self.settings = settings
        self.llm = llm
        self.language = language

    async def prep_async(self, shared: dict) -> dict:
        summary = RunSummary(
            source_name=shared[Store.SOURCE_NAME],
            translated_source_name=(
                self.settings.output.translated_source_name
                or f"{shared[Store.SOURCE_NAME]}_{self.language}"
            ),
            passages=len(shared[Store.PASSAGES]),
            chunks=len(shared[Store.CHUNKS_BY_ID]),
            review_rounds=shared.get(Store.ITER, 0),
            problems_open=len(shared.get(Store.LAST_PROBLEMS, [])),
            passages_needing_review=0,  # set in exec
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
            "open_problems": shared.get(Store.LAST_PROBLEMS, []),
            "glossary": shared[Store.GLOSSARY],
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

        review = review_entries(passages, by_passage, prep["open_problems"])
        summary.passages_needing_review = len(review)
        review_path = out_dir / f"{summary.translated_source_name}_review.json"
        review_path.write_text(
            json.dumps(
                {
                    "version": REVIEW_FORMAT_VERSION,
                    "passages": review,
                    "sense_choices": sense_choices(passages, by_passage, prep["glossary"]),
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        summary.review_file = str(review_path)
        report = asdict(summary)
        (out_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Exported {} | report: {}", path, out_dir / "run_report.json")
        return summary, report

    async def post_async(self, shared: dict, _, exec_res) -> str:
        shared[Store.RUN_REPORT] = exec_res[1]
        return "default"


def review_entries(
    passages: list[Passage], chunks_by_passage: dict[str, list[Chunk]], open_problems: list[Problem]
) -> list[dict]:
    """The passages a person should check, in source order.

    A passage is flagged by a translator uncertainty or by a *major*
    problem still open after the last review round. A flagged passage lists
    all its open problems, minor ones included.
    """
    problems_by_chunk: dict[str, list[Problem]] = {}
    for problem in open_problems:
        problems_by_chunk.setdefault(problem.chunk_id, []).append(problem)

    entries = []
    for passage in passages:
        chunks = sorted(chunks_by_passage.get(passage.passage_id, []), key=lambda c: c.index)
        uncertainties = [
            {"chunk_id": c.chunk_id, **u.model_dump()} for c in chunks for u in c.uncertainties
        ]
        problems = [p for c in chunks for p in problems_by_chunk.get(c.chunk_id, [])]
        reasons = []
        if uncertainties:
            reasons.append("uncertainty")
        if any(p.severity == "major" for p in problems):
            reasons.append("open_major_problem")
        if not reasons:
            continue
        entries.append(
            {
                "group_key": passage.group_key,
                "ayah_keys": list(passage.ayah_keys),
                "reasons": reasons,
                "uncertainties": uncertainties,
                "open_problems": [p.model_dump() for p in problems],
            }
        )
    return entries


def sense_choices(
    passages: list[Passage], chunks_by_passage: dict[str, list[Chunk]], glossary
) -> list[dict]:
    """Where a glossary term with several senses occurs, which sense the
    translation used (found in the output by the code, not asked of the
    model), so a reviewer can check the pick. In source order."""
    choices = []
    for passage in passages:
        for chunk in sorted(chunks_by_passage.get(passage.passage_id, []), key=lambda c: c.index):
            for entry in glossary.occurring(chunk.text):
                if len(entry.translations) < 2:
                    continue
                choices.append({
                    "group_key": passage.group_key,
                    "chunk_id": chunk.chunk_id,
                    "arabic": entry.arabic,
                    "senses": [s.model_dump() for s in entry.senses],
                    "used": senses_used(chunk.translation, entry),
                })
    return choices

