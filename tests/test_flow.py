
"""End-to-end: the whole graph on the sample data, fully offline.

Two scenarios:
1. dry-run echo LLM — happy path, loop exits immediately (clean critique).
2. scripted LLM — critic finds a problem once; the loop must cycle
   (fix -> recheck) before exporting.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tafsir_flow.flow import run_pipeline
from tafsir_flow.llm import EchoLLM
from tafsir_flow.schemas import Critique, ProblemDraft
from tafsir_flow.store import Store


def quote_from(prompt: str) -> str:
    """A real span of the translation in a critic prompt (the critic must quote it)."""
    return prompt.split("<translation>", 1)[1].split("</translation>", 1)[0].strip()[:12]


def test_end_to_end_dry_run(settings, echo_llm, prompts, profile):
    shared = asyncio.run(run_pipeline(settings, echo_llm, prompts, profile))

    # loader
    assert shared[Store.PASSAGES], "sample tafsir must yield passages"
    assert shared[Store.SOURCE_NAME]

    # chunker: chunks exist and know their verse context
    chunks = shared[Store.CHUNKS]
    assert chunks and all(c.context_ref for c in chunks)

    # echo translator: translation is the source text itself
    assert all(c.translation.strip() for c in chunks)

    # echo glossary finds no terms; the glossary file is still written
    assert len(shared[Store.GLOSSARY]) == 0
    assert (settings.output.dir / "glossary" / "en.json").exists()

    # echo critic: clean -> no review rounds
    assert shared[Store.ITER] == 0
    assert shared[Store.LAST_PROBLEMS] == []

    # numbers: echo copies the source, so the multiset check must be clean
    assert shared[Store.PROBLEMS][Store.NUMBERS] == []

    # exporter: QUL round trip — every ayah of every passage is covered by
    # a record with translated text (grouped entries repeat per covered ayah)
    report = shared[Store.RUN_REPORT]
    out_file = Path(report["output_file"])
    assert out_file.exists()
    exported = json.loads(out_file.read_text(encoding="utf-8"))
    assert exported, "export must not be empty"
    exported_ayahs: set[str] = set()
    for key, record in exported.items():
        # records are {"ayah_keys": [...], "text": ...} or a plain string
        if isinstance(record, str):
            assert record.strip()
            exported_ayahs.add(key)
        else:
            assert record["text"].strip()
            exported_ayahs.update(record["ayah_keys"])
    all_ayahs = {k for p in shared[Store.PASSAGES] for k in p.ayah_keys}
    assert exported_ayahs == all_ayahs
    assert report["llm_echo"] is True
    assert report["llm"]["translator"]["llm_calls"] == len(chunks)
    assert (settings.output.dir / "run_report.json").exists()


class OnceCriticalLLM(EchoLLM):
    """Echo LLM whose critic reports one problem, then goes silent; the
    reviewer really changes the text (so the recheck has new inputs)."""

    def __init__(self) -> None:
        super().__init__()
        self.critique_calls = 0
        self.review_calls = 0

    async def complete(self, spec, prompt):
        self.review_calls += 1
        return (await super().complete(spec, prompt)) + " (revised)"

    async def structured(self, spec, prompt, response_model):
        if response_model is Critique:
            self.critique_calls += 1
            if self.critique_calls == 1:
                return Critique(
                    problems=[
                        ProblemDraft(
                            kind="faithfulness", severity="major",
                            quote=quote_from(prompt), explanation="fix this",
                        )
                    ]
                )
            return Critique()
        return await super().structured(spec, prompt, response_model)


def test_review_loop_cycles_until_clean(settings, prompts, profile):
    llm = OnceCriticalLLM()
    shared = asyncio.run(run_pipeline(settings, llm, prompts, profile))

    # one fix round. Round 1 critiques every chunk; the recheck only pays
    # for the ONE revised chunk — unchanged chunks come from the cache.
    n_chunks = len(shared[Store.CHUNKS])
    assert llm.critique_calls == n_chunks + 1
    assert llm.review_calls == 1
    assert shared[Store.ITER] == 1
    assert shared[Store.LAST_PROBLEMS] == []
    assert shared[Store.RUN_REPORT]["review_rounds"] == 1
    assert sum(c.translation.endswith("(revised)") for c in shared[Store.CHUNKS]) == 1
    assert shared[Store.RUN_REPORT]["output_file"]
