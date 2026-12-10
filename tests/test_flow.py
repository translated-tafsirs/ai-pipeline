"""End-to-end tests on the sample QUL data with the echo LLM (fully offline).

1. Happy path: loader -> chunker -> extractors (degraded) -> echo translation
   -> aggregator ('done') -> exporter; export must round-trip through the QUL
   loader with identical grouped ranges.
2. Review loop: a translator stub that damages a number must push the flow
   through the Aggregator <-> Reviewer cycle until the iteration cap, then
   still export with the unresolved problems recorded.
"""

import asyncio
import json
from pathlib import Path

from tafsir_flow.flow import build_flow
from tafsir_flow.nodes.translator import TranslatorNode


def run(settings, echo_llm, prompts, chunker, english_profile) -> dict:
    shared = {
        "profile": english_profile,
        "profile_code": "en",
        "iter": 0,
        "echo": True,
    }
    flow = build_flow(settings, llm=echo_llm, prompts=prompts, chunker=chunker)
    asyncio.run(flow.run_async(shared))
    return shared


def test_happy_path_end_to_end_and_qul_roundtrip(
    settings, echo_llm, prompts, chunker, english_profile, qul
):
    shared = run(settings, echo_llm, prompts, chunker, english_profile)

    # passages == unique tafsir entries; chunks cover every passage
    assert len(shared["passages"]) == 5
    assert len(shared["chunks"]) == 5
    assert all(chunk.translation for chunk in shared["chunks"])

    # echo copy-through: translation text equals source text
    assert shared["chunks"][0].translation == shared["chunks"][0].text

    # export written and QUL-compatible
    tafsir_path = Path(shared["outputs"]["tafsir_json"])
    report_path = Path(shared["outputs"]["run_report"])
    assert tafsir_path.exists() and report_path.exists()

    out = qul.load_qul_tafsir(tafsir_path)
    src = qul.load_qul_tafsir(settings.loader.tafsir_path)
    out_entries = out.unique_tafsir_entries(settings.output.translated_source_name)
    src_entries = src.unique_tafsir_entries("sample_tafsir")
    assert [e.range for e in out_entries] == [e.range for e in src_entries]
    assert [e.group_key for e in out_entries] == [e.group_key for e in src_entries]
    # grouped passage translated once, text carried over (echo mode)
    assert out_entries[0].text == src_entries[0].text

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["echo_mode"] is True
    assert report["unresolved_problems"] == []
    assert report["iterations"] == 0


def test_review_loop_cycles_then_terminates(
    settings, echo_llm, prompts, chunker, english_profile, monkeypatch
):
    async def damaged_translation(self, item):
        # simulate a translation that changed 114 -> 113
        return item["chunk"]["text"].replace("١١٤", "١١٣", 1)

    monkeypatch.setattr(TranslatorNode, "exec_async", damaged_translation)
    shared = run(settings, echo_llm, prompts, chunker, english_profile)

    # loop ran until the cap (translator keeps re-damaging, echo reviewer can't fix)
    assert shared["iter"] == settings.review.max_iterations
    problems = shared["last_problems"]
    assert problems, "number mismatch must be aggregated as a problem"
    assert any(p.kind in ("number", "reference") for p in problems)
    assert any("114" in p.quote for p in problems)

    # flow still terminated and exported, with unresolved problems recorded
    report = json.loads(Path(shared["outputs"]["run_report"]).read_text(encoding="utf-8"))
    assert report["iterations"] == settings.review.max_iterations
    assert report["unresolved_problems"]
