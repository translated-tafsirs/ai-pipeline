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
from tafsir_flow.schemas import Critique, ProblemDraft
from tafsir_flow.services.llm import LLMService
from tafsir_flow.store import Store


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

    # degraded GLiNER2 -> empty terms -> empty glossary (no crash)
    assert shared[Store.GLOSSARY] == {}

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
    assert report["llm_echo"] is True and report["extraction_degraded"] is True
    assert (settings.output.dir / "run_report.json").exists()


class OnceCriticalLLM(LLMService):
    """Echo LLM whose critic reports one problem, then goes silent."""

    def __init__(self) -> None:
        super().__init__(echo=True)
        self.critique_calls = 0

    async def structured(self, spec, prompt, response_model):
        if response_model is Critique:
            self.critique_calls += 1
            if self.critique_calls == 1:
                return Critique(
                    problems=[
                        ProblemDraft(
                            kind="style", severity="minor",
                            quote="x", explanation="polish this",
                        )
                    ]
                )
            return Critique()
        return await super().structured(spec, prompt, response_model)


def test_review_loop_cycles_until_clean(settings, prompts, profile):
    llm = OnceCriticalLLM()
    shared = asyncio.run(run_pipeline(settings, llm, prompts, profile))

    # one fix round: the critic runs once per chunk per critique round
    # (first round flags a problem, the recheck after review is clean)
    n_chunks = len(shared[Store.CHUNKS])
    assert llm.critique_calls == 2 * n_chunks
    assert shared[Store.ITER] == 1
    assert shared[Store.LAST_PROBLEMS] == []
    assert shared[Store.RUN_REPORT]["review_rounds"] == 1
    # echo reviewer keeps the translation unchanged but the loop must have run
    assert shared[Store.RUN_REPORT]["output_file"]
