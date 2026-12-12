"""Resume through the LLM result cache.

The guarantees that matter end-to-end, all offline:

* a finished run, run again, makes ZERO LLM calls;
* settings that don't affect a result never force a redo;
* a change that does affect results redoes only what it touches;
* one failing item never loses the others (and a hard kill loses nothing
  that was recorded);
* the record files survive being reformatted, damaged, or written by an
  older/newer version of the schemas.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tafsir_flow.cache import CachingLLM, ResultCache, read_records
from tafsir_flow.flow import run_pipeline
from tafsir_flow.nodes._batch import StepFailed
from tafsir_flow.schemas import Critique, Glossary, TafsirTranslation
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary, PromptSpec
from tafsir_flow.store import Store

ROOT = Path(__file__).resolve().parents[1]


class CountingLLM:
    """Echo LLM with per-step call counters ("nothing was repeated" becomes
    directly assertable) and an optional per-chunk failure switch."""

    def __init__(self, fail_on: str | None = None) -> None:
        self._inner = LLMService(echo=True)
        self.fail_on = fail_on
        self.counts = {"glossary": 0, "translator": 0, "critic": 0, "reviewer": 0}
        self.translated: list[str] = []

    echo = True

    def model_id(self, name: str) -> str:
        return "echo"

    async def structured(self, spec, prompt, response_model):
        if self.fail_on and self.fail_on in prompt and response_model is TafsirTranslation:
            raise RuntimeError("provider error")
        step = {Glossary: "glossary", TafsirTranslation: "translator", Critique: "critic"}
        self.counts[step[response_model]] += 1
        if response_model is TafsirTranslation:
            self.translated.append(prompt)
        return await self._inner.structured(spec, prompt, response_model)

    async def complete(self, spec, prompt):
        self.counts["reviewer"] += 1
        return await self._inner.complete(spec, prompt)


def _run(settings, prompts, profile, llm):
    return asyncio.run(run_pipeline(settings, llm, prompts, profile))


# ------------------------------------------------------------ end to end


def test_rerunning_a_finished_run_makes_no_llm_calls(settings, prompts, profile):
    first = CountingLLM()
    shared1 = _run(settings, prompts, profile, first)
    assert first.counts["translator"] == len(shared1[Store.CHUNKS])

    second = CountingLLM()
    shared2 = _run(settings, prompts, profile, second)
    assert sum(second.counts.values()) == 0
    report = shared2[Store.RUN_REPORT]
    assert report["llm"]["translator"] == {"llm_calls": 0, "cache_hits": len(shared2[Store.CHUNKS])}
    for key in ("passages", "chunks", "review_rounds", "problems_total"):
        assert report[key] == shared1[Store.RUN_REPORT][key]
    assert [c.translation for c in shared2[Store.CHUNKS]] == [
        c.translation for c in shared1[Store.CHUNKS]
    ]


def test_settings_that_do_not_affect_results_keep_everything(settings, prompts, profile):
    _run(settings, prompts, profile, CountingLLM())
    settings.output.translated_source_name = "renamed_export"
    settings.review.max_iterations = 5
    settings.llm.max_concurrency = 1
    llm = CountingLLM()
    _run(settings, prompts, profile, llm)
    assert sum(llm.counts.values()) == 0


def test_moving_the_output_folder_keeps_everything(settings, prompts, profile, tmp_path):
    _run(settings, prompts, profile, CountingLLM())
    moved = tmp_path / "elsewhere" / "output"
    shutil.copytree(settings.output.dir, moved)
    settings.output.dir = moved
    llm = CountingLLM()
    _run(settings, prompts, profile, llm)
    assert sum(llm.counts.values()) == 0


def test_raising_the_limit_reuses_the_first_passages(settings, prompts, profile):
    settings.loader.limit = 2
    small = _run(settings, prompts, profile, CountingLLM())
    reused = len(small[Store.CHUNKS])

    settings.loader.limit = None
    llm = CountingLLM()
    full = _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == len(full[Store.CHUNKS]) - reused


def test_changing_the_critic_prompt_keeps_translations(settings, profile, tmp_path):
    prompts_dir = tmp_path / "prompts"
    shutil.copytree(ROOT / "prompts", prompts_dir)
    _run(settings, PromptLibrary(prompts_dir), profile, CountingLLM())

    critic = prompts_dir / "critic.prompt"
    critic.write_text(critic.read_text(encoding="utf-8") + "\nBe extra strict.\n", "utf-8")
    llm = CountingLLM()
    shared = _run(settings, PromptLibrary(prompts_dir), profile, llm)
    assert llm.counts["translator"] == 0, "translations do not depend on the critic"
    assert llm.counts["critic"] == len(shared[Store.CHUNKS])


def test_fresh_ignores_records_but_deletes_nothing(settings, prompts, profile):
    _run(settings, prompts, profile, CountingLLM())
    path = settings.checkpoint_dir / "translator.jsonl"
    before = len(read_records(path))

    settings.checkpoint.fresh = True
    llm = CountingLLM()
    shared = _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == len(shared[Store.CHUNKS])
    assert len(read_records(path)) == before * 2, "old records kept, new ones appended"


def test_no_checkpoint_records_nothing(settings, prompts, profile):
    settings.checkpoint.enabled = False
    llm = CountingLLM()
    shared = _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == len(shared[Store.CHUNKS])
    assert not settings.checkpoint_dir.exists()


def test_one_failing_chunk_loses_no_other_work(settings, prompts, profile):
    # the text of the 1:3 passage — the only chunk whose prompt contains it
    marker = "الرحمن والرحيم اسمان"
    failing = CountingLLM(fail_on=marker)
    with pytest.raises(StepFailed, match="1 of .* item\\(s\\) failed"):
        _run(settings, prompts, profile, failing)
    completed = failing.counts["translator"]
    assert completed >= 1, "the other chunks finished despite the failure"

    retry = CountingLLM()
    shared = _run(settings, prompts, profile, retry)
    assert retry.counts["translator"] == 1, "only the failed chunk is translated again"
    assert completed + 1 == len(shared[Store.CHUNKS])
    assert all(c.translation.strip() for c in shared[Store.CHUNKS])


def test_hard_kill_mid_translation_then_resume(settings, prompts, profile, tmp_path):
    """A subprocess os._exit(9)s (no unwinding, no cleanup) once two
    translations are recorded. The fsynced records must survive and the
    rerun must not translate those chunks again."""
    records = settings.checkpoint_dir / "translator.jsonl"
    runner = tmp_path / "crash_runner.py"
    runner.write_text(
        "import asyncio, os\n"
        "from pathlib import Path\n"
        "from tafsir_flow.flow import run_pipeline\n"
        "from tafsir_flow.services.llm import LLMService\n"
        "from tafsir_flow.services.prompts import PromptLibrary\n"
        "from tafsir_flow.settings import TafsirFlowSettings, load_profile\n"
        f"root = Path({str(ROOT)!r})\n"
        "cfg = TafsirFlowSettings.load(root / 'config' / 'pipeline.yaml', root=root)\n"
        f"cfg.output.dir = Path({str(settings.output.dir)!r})\n"
        "cfg.llm.max_concurrency = 1\n"
        f"records = Path({str(records)!r})\n"
        "class Killer(LLMService):\n"
        "    async def structured(self, spec, prompt, model):\n"
        "        if spec.name == 'translator' and records.exists() \\\n"
        "                and len(records.read_text('utf-8').splitlines()) >= 2:\n"
        "            os._exit(9)\n"
        "        return await super().structured(spec, prompt, model)\n"
        "asyncio.run(run_pipeline(cfg, Killer(echo=True), PromptLibrary(root / 'prompts'),\n"
        "                         load_profile(root / 'profiles', 'en')))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 9, f"runner should have been killed: {proc.stderr[-800:]}"
    assert len(read_records(records)) == 2

    llm = CountingLLM()
    shared = _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == len(shared[Store.CHUNKS]) - 2


def test_reformatted_record_file_is_still_used(settings, prompts, profile):
    _run(settings, prompts, profile, CountingLLM())
    path = settings.checkpoint_dir / "translator.jsonl"
    records = read_records(path)
    # pretty-print every record, as an editor's "format document" would
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False, indent=4) for r in records),
                    encoding="utf-8")
    llm = CountingLLM()
    _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == 0


def test_damaged_record_is_redone_and_the_rest_kept(settings, prompts, profile):
    first = _run(settings, prompts, profile, CountingLLM())
    path = settings.checkpoint_dir / "translator.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0][: len(lines[0]) // 2]  # corrupt the first record
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    llm = CountingLLM()
    _run(settings, prompts, profile, llm)
    assert llm.counts["translator"] == 1
    assert len(first[Store.CHUNKS]) > 1


# ------------------------------------------------------------ unit level


def test_read_records_accepts_jsonl_pretty_json_arrays_and_torn_tails(tmp_path):
    path = tmp_path / "step.jsonl"
    path.write_text(
        '{"key": "a", "value": 1}\n'
        '{\n  "key": "b",\n  "value": 2\n}\n'
        '[{"key": "c", "value": 3}]\n'
        '{"key": "d", "val',  # killed mid-write
        encoding="utf-8",
    )
    assert [r["key"] for r in read_records(path)] == ["a", "b", "c"]


def test_last_record_for_a_key_wins_and_newer_formats_are_ignored(tmp_path):
    path = tmp_path / "step.jsonl"
    path.write_text(
        '{"v": 1, "key": "k", "value": "old"}\n'
        '{"v": 1, "key": "k", "value": "new"}\n'
        '{"v": 99, "key": "z", "value": "from the future"}\n',
        encoding="utf-8",
    )
    cache = ResultCache(tmp_path)
    assert cache.get("step", "k") == "new"
    assert cache.get("step", "z") is None


def _spec(model: str = "translator") -> PromptSpec:
    return PromptSpec(name="translator", model=model, temperature=0.2,
                      response_model_name="TafsirTranslation")


class FixedLLM:
    echo = False

    def __init__(self, model: str = "provider/model-a") -> None:
        self.model = model
        self.calls = 0

    def model_id(self, name: str) -> str:
        return self.model

    async def structured(self, spec, prompt, response_model):
        self.calls += 1
        return response_model(translation=f"answer {self.calls}")


def test_old_records_survive_schema_changes(tmp_path):
    """A record written before a field was added (or with a field that was
    since removed) still validates against the current model."""
    inner = FixedLLM()
    llm = CachingLLM(inner, ResultCache(tmp_path))
    key = llm._key(_spec(), "TafsirTranslation", "prompt")
    (tmp_path / "translator.jsonl").write_text(
        json.dumps({"v": 1, "key": key, "value": {"translation": "kept", "removed_field": 1}})
        + "\n", encoding="utf-8",
    )
    result = asyncio.run(llm.structured(_spec(), "prompt", TafsirTranslation))
    assert result.translation == "kept" and inner.calls == 0


def test_switching_the_concrete_model_redoes_the_work(tmp_path):
    cache = ResultCache(tmp_path)
    a = asyncio.run(CachingLLM(FixedLLM("provider/a"), cache).structured(
        _spec(), "p", TafsirTranslation))
    b_inner = FixedLLM("provider/b")
    asyncio.run(CachingLLM(b_inner, cache).structured(_spec(), "p", TafsirTranslation))
    assert b_inner.calls == 1 and a.translation == "answer 1"
