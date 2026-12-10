"""Node-level test of the target-side NumberExtractor: source baseline vs a
damaged translation must produce number/reference problems."""

import asyncio

from tafsir_flow.nodes.extractors import NumberExtractorNode
from tafsir_flow.schemas import Chunk


def make_settings():
    from pathlib import Path

    from tafsir_flow.settings import TafsirFlowSettings

    root = Path(__file__).resolve().parents[1]
    return TafsirFlowSettings.load(root / "config" / "pipeline.yaml", root=root)


def run_node(node, shared):
    asyncio.run(node.run_async(shared))


def test_source_side_builds_baseline():
    chunk = Chunk(chunk_id="p#c0", passage_id="p", index=0, text="في عام ١٤٣٨: حدث ٢:٢٥٥")
    shared = {"chunks": [chunk]}
    run_node(NumberExtractorNode(make_settings(), side="source"), shared)
    profile = shared["source_numbers"]["p#c0"]
    assert profile.refs == {"2:255": 1}
    assert profile.numbers == {"1438": 1}


def test_target_side_flags_mismatch():
    shared = {
        "chunks": [
            Chunk(
                chunk_id="p#c0",
                passage_id="p",
                index=0,
                text="في عام ١٤٣٨: حدث ٢:٢٥٥",
                translation="In the year 1438: the event 2:255",
            ),
            Chunk(
                chunk_id="p#c1",
                passage_id="p",
                index=1,
                text="وعدد الآيات ٧",
                translation="And the number of verses 5",
            ),
        ]
    }
    run_node(NumberExtractorNode(make_settings(), side="source"), shared)
    shared["chunks"][0].translation = "In the year 1438: the event"  # dropped 2:255
    run_node(NumberExtractorNode(make_settings(), side="target"), shared)

    problems = shared["problems"]["numbers"]
    kinds = {p.kind for p in problems}
    assert "reference" in kinds
    assert any("2:255" in p.quote for p in problems)
    assert any("7" in p.quote for p in problems)


def test_target_side_clean_when_numbers_preserved():
    chunk = Chunk(
        chunk_id="p#c0", passage_id="p", index=0, text="عددها ١١٤", translation="Their count is 114"
    )
    shared = {"chunks": [chunk]}
    run_node(NumberExtractorNode(make_settings(), side="source"), shared)
    run_node(NumberExtractorNode(make_settings(), side="target"), shared)
    assert shared["problems"]["numbers"] == []
