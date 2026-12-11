"""Checkpoint / resume: codec, atomicity, fingerprint, and the guarantees
that matter end-to-end — an interrupted run resumes without repeating any
completed paid step, and a completed run resumes as a pure re-export.

All scenarios run offline (echo LLM). The counting LLM makes "no work was
repeated" directly observable.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pocketflow import AsyncNode
from tafsir_flow.checkpoint import (
    STEP_CRITIC,
    STEP_REVIEWER,
    STEP_TERMS_SOURCE,
    STEP_TRANSLATOR,
    CheckpointError,
    CheckpointService,
    StoreCodec,
    checkpointed,
)
from tafsir_flow.flow import run_pipeline
from tafsir_flow.nodes.aggregate import AggregatorNode
from tafsir_flow.nodes.critic import CriticNode
from tafsir_flow.nodes.translate import TranslatorNode
from tafsir_flow.numbers import NumberFacts
from tafsir_flow.schemas import (
    Chunk,
    Critique,
    Glossary,
    Passage,
    Problem,
    TafsirTranslation,
)
from tafsir_flow.services.llm import LLMService
from tafsir_flow.settings import ReviewConfig, TafsirFlowSettings
from tafsir_flow.store import Store

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- fixtures


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="sample_tafsir:1-7#c0", passage_id="sample_tafsir:1-7",
        index=0, text="نص تفسير", translation="an explanation",
        context_ref="1:1-1:2", verses="بِسْمِ اللهِ",
    )


def _problem(chunk_id: str) -> Problem:
    return Problem(
        chunk_id=chunk_id, kind="style", severity="minor",
        quote="q", explanation="e", suggestion="s",
    )


def _sample_shared() -> dict:
    """One representative value for EVERY checkpointed store key."""
    chunk = _chunk()
    problem = _problem(chunk.chunk_id)
    return {
        Store.SOURCE_NAME: "sample_tafsir",
        Store.PASSAGES: [Passage(
            passage_id="sample_tafsir:1-7", source_name="sample_tafsir",
            group_key="1-7", ayah_keys=("1:1", "1:2"),
            text="نص تفسير", verses="بِسْمِ اللهِ",
        )],
        Store.CHUNKS: [chunk],
        Store.CHUNKS_BY_ID: {chunk.chunk_id: chunk},
        Store.SOURCE_TERMS: {chunk.chunk_id: ["الرحمن", "الله تعالى"]},
        Store.TARGET_TERMS: {chunk.chunk_id: ["the Merciful"]},
        Store.GLOSSARY: {"الرحمن": "the Merciful"},
        Store.SOURCE_NUMBERS: {chunk.chunk_id: NumberFacts(verse_refs=["1:1"], digits=[7])},
        Store.PROBLEMS: {Store.CRITIC: [problem], Store.TERMINOLOGY: [], Store.NUMBERS: []},
        Store.PROBLEMS_ROUND: {Store.CRITIC: 1, Store.TERMINOLOGY: 1, Store.NUMBERS: 1},
        Store.TARGET_TERMS_ROUNDS: {chunk.chunk_id: 1},
        Store.REVIEWER_ROUND: 1,
        Store.AGGREGATOR_ROUND: 0,
        Store.ITER: 1,
        Store.LAST_PROBLEMS: [problem],
        Store.ITERATION_PROBLEMS: [{"chunk_id": "x", "kind": "other"}],
        Store.LAST_DECISION: "done",
        Store.RESUMED: True,
        Store.RUN_REPORT: {"chunks": 1, "review_rounds": 1},
    }


# ---------------------------------------------------------------- codec


def test_codec_roundtrip_preserves_every_key():
    shared = _sample_shared()
    restored = StoreCodec().decode(StoreCodec().encode(shared))
    assert sorted(restored) == sorted(shared)
    for key, value in shared.items():
        assert restored[key] == value, f"roundtrip changed {key}"


def test_codec_rebuilds_tuples_models_and_dataclasses():
    shared = _sample_shared()
    restored = StoreCodec().decode(StoreCodec().encode(shared))
    # tuple field survives the JSON list round trip
    passage = restored[Store.PASSAGES][0]
    assert passage.ayah_keys == ("1:1", "1:2") and isinstance(passage.ayah_keys, tuple)
    # pydantic models and dataclasses are real objects again
    assert isinstance(restored[Store.LAST_PROBLEMS][0], Problem)
    chunk_id = next(iter(shared[Store.SOURCE_NUMBERS]))
    facts = restored[Store.SOURCE_NUMBERS][chunk_id]
    assert facts == NumberFacts(verse_refs=["1:1"], digits=[7])
    assert restored[Store.CHUNKS_BY_ID][chunk_id] == shared[Store.CHUNKS_BY_ID][chunk_id]


def test_decode_restores_chunk_identity_across_keys():
    """CHUNKS and CHUNKS_BY_ID must be the same objects after a restore —
    otherwise a per-item journal replay (which mutates chunks_by_id) is
    invisible to nodes iterating the chunks list. This exact divergence
    made replayed translations vanish once."""
    shared = _sample_shared()
    restored = StoreCodec().decode(StoreCodec().encode(shared))
    chunk = restored[Store.CHUNKS][0]
    assert restored[Store.CHUNKS_BY_ID][chunk.chunk_id] is chunk
    # a replay-style mutation is visible through BOTH keys
    chunk.translation = "replayed"
    assert restored[Store.CHUNKS_BY_ID][chunk.chunk_id].translation == "replayed"


def test_codec_rejects_unknown_keys():
    with pytest.raises(ValueError, match="no checkpoint codec"):
        StoreCodec().encode({"not_a_store_key": 1})
    with pytest.raises(ValueError, match="unknown store key"):
        StoreCodec().decode({"not_a_store_key": 1})


# --------------------------------------------------------------- service


def test_save_is_atomic_and_load_roundtrips(settings: TafsirFlowSettings, profile):
    svc = CheckpointService(settings, profile)
    svc.save(_sample_shared(), label="test")
    assert svc.path.exists()
    assert not svc.path.with_suffix(".tmp").exists(), "tmp file must be replaced"
    payload = json.loads(svc.path.read_text(encoding="utf-8"))
    assert payload["meta"]["fingerprint"]
    restored = svc.load()
    assert restored[Store.LAST_DECISION] == "done"
    assert restored[Store.ITER] == 1


def test_load_returns_none_when_absent(settings: TafsirFlowSettings, profile):
    assert CheckpointService(settings, profile).load() is None


def test_corrupt_checkpoint_starts_fresh(settings: TafsirFlowSettings, profile):
    svc = CheckpointService(settings, profile)
    svc.path.parent.mkdir(parents=True, exist_ok=True)
    svc.path.write_text("{not json", encoding="utf-8")
    assert svc.load() is None  # warn + fresh, never crash the run


def test_config_mismatch_raises_with_fresh_hint(settings: TafsirFlowSettings, profile):
    svc = CheckpointService(settings, profile)
    svc.save(_sample_shared(), label="test")
    changed = settings.model_copy(deep=True)
    changed.loader.limit = 1  # any config change must invalidate the checkpoint
    with pytest.raises(CheckpointError, match="--fresh"):
        CheckpointService(changed, profile).load()


def test_discard_removes_checkpoint(settings: TafsirFlowSettings, profile):
    svc = CheckpointService(settings, profile)
    svc.save(_sample_shared(), label="test")
    svc.discard()
    assert not svc.path.exists()


def test_checkpointed_subclass_saves_on_post(settings: TafsirFlowSettings, profile):
    class Marker(AsyncNode):
        async def prep_async(self, shared):
            return None

        async def exec_async(self, _):
            return None

        async def post_async(self, shared, _, __):
            shared[Store.SOURCE_NAME] = "written-by-node"
            return "default"

    svc = CheckpointService(settings, profile)
    node = checkpointed(Marker, svc)()
    asyncio.run(node.run_async({}))
    restored = svc.load()
    assert restored[Store.SOURCE_NAME] == "written-by-node"


def test_checkpointed_is_passthrough_without_service():
    node = checkpointed(MarkerNode, None)()
    shared: dict = {}
    assert asyncio.run(node.run_async(shared)) == "default"


def test_checkpointed_resolves_through_the_running_instance():
    """The orchestrator runs copy.copy(node) before every step. A copy must
    resolve post_async through ITS OWN instance state — this is the exact
    bug the subclass factory exists to prevent (see checkpoint.py)."""
    import copy as copy_mod

    class Stateful(AsyncNode):
        def __init__(self):
            super().__init__()
            self.saw_in_prep = False

        async def prep_async(self, shared):
            self.saw_in_prep = True  # set on the copy that actually runs
            return None

        async def exec_async(self, _):
            return None

        async def post_async(self, shared, _, __):
            shared["post_saw_prep_flag"] = self.saw_in_prep
            return "default"

    node = checkpointed(Stateful, None)()
    copy = copy_mod.copy(node)
    shared: dict = {}
    asyncio.run(copy._run_async(shared))
    assert shared["post_saw_prep_flag"] is True, (
        "post must run on the same instance that ran prep"
    )


class MarkerNode(AsyncNode):
    async def prep_async(self, shared):
        return None

    async def exec_async(self, _):
        return None

    async def post_async(self, shared, _, __):
        return "default"


# ---------------------------------------------------- aggregator replay


def test_aggregator_replays_decision_after_crash():
    """Crash between 'fix' and the new round's critique: replay, don't
    re-merge (re-merging stale buckets would increment ITER a second time
    and burn a review round on unchanged problems)."""
    node = AggregatorNode(ReviewConfig(max_iterations=3))
    shared = {
        Store.ITER: 1,                       # incremented by the lost decision
        Store.AGGREGATOR_ROUND: 0,           # decision closed round 0
        Store.LAST_PROBLEMS: [_problem("c0")],
        Store.LAST_DECISION: "fix",
        Store.PROBLEMS_ROUND: {Store.CRITIC: 0},  # round 1 critique never ran
        Store.PROBLEMS: {Store.CRITIC: [_problem("c0")]},
    }
    assert asyncio.run(node.prep_async(shared)) is None
    assert asyncio.run(node.exec_async(None)) is None
    assert asyncio.run(node.post_async(shared, None, None)) == "fix"
    assert shared[Store.ITER] == 1, "replay must not increment the round again"


def test_aggregator_re_merges_on_normal_loop_arrival():
    """Identical-looking state BUT with this round's critique done: the
    aggregator must re-merge, not replay."""
    node = AggregatorNode(ReviewConfig(max_iterations=3))
    shared = {
        Store.ITER: 1,
        Store.AGGREGATOR_ROUND: 0,
        Store.LAST_PROBLEMS: [_problem("c0")],
        Store.LAST_DECISION: "fix",
        Store.PROBLEMS_ROUND: {Store.CRITIC: 1},  # round 1 critique HAS run
        Store.PROBLEMS: {Store.CRITIC: []},       # ...and found nothing
    }
    assert asyncio.run(node.prep_async(shared)) == []  # re-merged fresh buckets
    assert asyncio.run(node.post_async(shared, [], [])) == "done"


# --------------------------------------------------- end-to-end resume


class CountingLLM:
    """Echo LLM with a per-step call counter — makes "nothing was repeated"
    directly assertable instead of inferred."""

    def __init__(self) -> None:
        self._inner = LLMService(echo=True)
        self.glossary_calls = 0
        self.translate_calls = 0
        self.critique_calls = 0
        self.review_calls = 0

    @property
    def echo(self) -> bool:
        return True

    async def structured(self, spec, prompt, response_model):
        if response_model is Glossary:
            self.glossary_calls += 1
        elif response_model is TafsirTranslation:
            self.translate_calls += 1
        elif response_model is Critique:
            self.critique_calls += 1
        return await self._inner.structured(spec, prompt, response_model)

    async def complete(self, spec, prompt):
        self.review_calls += 1
        return await self._inner.complete(spec, prompt)


def _run(settings, prompts, profile, llm):
    return asyncio.run(run_pipeline(settings, llm, prompts, profile))


def test_completed_run_resumes_as_pure_reexport(settings, prompts, profile):
    first = CountingLLM()
    shared1 = _run(settings, prompts, profile, first)
    total_first = (
        first.glossary_calls + first.translate_calls
        + first.critique_calls + first.review_calls
    )
    assert total_first > 0

    second = CountingLLM()
    shared2 = _run(settings, prompts, profile, second)

    assert second.glossary_calls == 0
    assert second.translate_calls == 0
    assert second.critique_calls == 0
    assert second.review_calls == 0
    assert shared2[Store.RUN_REPORT]["resumed"] is True
    # the re-export reproduced the original run's numbers
    for key in ("passages", "chunks", "review_rounds", "problems_total", "glossary_terms"):
        assert shared2[Store.RUN_REPORT][key] == shared1[Store.RUN_REPORT][key]


def test_interrupted_run_resumes_without_repeating_paid_work(
    settings, prompts, profile, monkeypatch
):
    llm1 = CountingLLM()

    async def crash(self, item):
        raise RuntimeError("simulated hard kill mid-pipeline")

    monkeypatch.setattr(CriticNode, "exec_async", crash)
    with pytest.raises(RuntimeError, match="simulated hard kill"):
        _run(settings, prompts, profile, llm1)

    monkeypatch.undo()
    llm2 = CountingLLM()
    shared = _run(settings, prompts, profile, llm2)

    n_chunks = len(shared[Store.CHUNKS])
    # everything BEFORE the crash point is restored: glossary (when one was
    # built) and every chunk translation exist once, from run 1 only
    assert llm1.translate_calls == n_chunks
    assert llm1.glossary_calls in (0, 1)  # 1 with the ML stack, 0 degraded
    assert llm2.glossary_calls == 0
    assert llm2.translate_calls == 0
    # the interrupted step (critic) redoes exactly its own work
    assert llm1.critique_calls == 0
    assert llm2.critique_calls == n_chunks
    assert shared[Store.RUN_REPORT]["resumed"] is True
    assert shared[Store.RUN_REPORT]["review_rounds"] == 0
    assert shared[Store.LAST_PROBLEMS] == []


def test_fresh_reruns_everything(settings, prompts, profile):
    _run(settings, prompts, profile, CountingLLM())
    settings.checkpoint.fresh = True  # CLI --fresh lands here
    llm = CountingLLM()
    shared = _run(settings, prompts, profile, llm)
    assert llm.translate_calls == len(shared[Store.CHUNKS]), "--fresh ignores the checkpoint"
    assert shared[Store.RUN_REPORT]["resumed"] is False


def test_disabled_checkpoint_never_loads(settings, prompts, profile):
    _run(settings, prompts, profile, CountingLLM())
    settings.checkpoint.enabled = False  # CLI --no-checkpoint lands here
    llm = CountingLLM()
    shared = _run(settings, prompts, profile, llm)
    assert llm.translate_calls > 0, "disabled checkpointing means a full run"
    assert shared[Store.RUN_REPORT]["resumed"] is False


# ------------------------------------------------------------ per-item journal


def test_save_item_and_load_journal_roundtrip(settings, profile):
    svc = CheckpointService(settings, profile)
    svc.save_item(STEP_TRANSLATOR, "c0", {"translation": "first"})
    svc.save_item(STEP_TRANSLATOR, "c1", {"translation": "second"})
    entries = svc.load_journal(STEP_TRANSLATOR)
    assert entries == [
        {"key": "c0", "translation": "first"},
        {"key": "c1", "translation": "second"},
    ]
    svc.clear_journal(STEP_TRANSLATOR)
    assert svc.load_journal(STEP_TRANSLATOR) == []


def test_journal_tolerates_torn_trailing_line(settings, profile):
    svc = CheckpointService(settings, profile)
    svc.save_item(STEP_TRANSLATOR, "c0", {"translation": "ok"})
    svc.save_item(STEP_TRANSLATOR, "c1", {"translation": "ok too"})
    # simulate a kill mid-append: an unterminated line after the good ones
    with open(svc._journal_path(STEP_TRANSLATOR), "a", encoding="utf-8") as journal:
        journal.write('{"key": "c2", "translatio')
    entries = svc.load_journal(STEP_TRANSLATOR)
    assert [e["key"] for e in entries] == ["c0", "c1"], "torn line must be skipped"


def test_replay_into_merges_every_step(settings, profile):
    svc = CheckpointService(settings, profile)
    shared = _sample_shared()
    chunk_id = shared[Store.CHUNKS][0].chunk_id
    by_id = shared[Store.CHUNKS_BY_ID]
    # a fresh store: translations not yet present, round 0 in progress
    by_id[chunk_id].translation = ""
    shared[Store.ITER] = 0
    shared[Store.PROBLEMS] = {}
    shared[Store.SOURCE_TERMS] = {}
    shared[Store.TARGET_TERMS] = {}
    shared[Store.TARGET_TERMS_ROUNDS] = {}

    svc.save_item(STEP_TRANSLATOR, chunk_id, {"translation": "from the journal"})
    svc.save_item(STEP_CRITIC, chunk_id, {"round": 0, "problems": [
        _problem(chunk_id).model_dump()
    ]})
    svc.save_item(STEP_TERMS_SOURCE, chunk_id, {"terms": ["الرحمن"]})
    svc.save_item(STEP_REVIEWER, chunk_id, {"round": 5, "translation": "WRONG ROUND"})

    replayed = svc.replay_into(shared)

    assert replayed[STEP_TRANSLATOR] == 1
    assert by_id[chunk_id].translation == "from the journal"
    assert replayed[STEP_CRITIC] == 1
    assert [p.chunk_id for p in shared[Store.PROBLEMS][Store.CRITIC]] == [chunk_id]
    assert shared[Store.SOURCE_TERMS][chunk_id] == ["الرحمن"]
    # the round-5 review entry must NOT be replayed into a round-0 store
    assert by_id[chunk_id].review_round == -1
    svc.clear_all_journals()


def test_replay_without_store_discards_stale_journals(settings, profile):
    svc = CheckpointService(settings, profile)
    svc.save_item(STEP_TRANSLATOR, "c0", {"translation": "orphan"})
    replayed = svc.replay_into({})  # no checkpoint to merge into
    assert replayed == {}
    assert svc.load_journal(STEP_TRANSLATOR) == []


def test_interrupted_mid_node_resumes_without_repeating_items(
    settings, prompts, profile, tmp_path, monkeypatch
):
    """THE scenario behind 'the checkpoint system is not resuming': a crash
    DURING the translation batch. With the per-item journal, the chunks
    already translated are replayed and never sent again."""
    # probe run (separate output dir) to learn the deterministic chunk order
    probe = settings.model_copy(deep=True)
    probe.output.dir = tmp_path / "probe"
    crash_on = _run(probe, prompts, profile, CountingLLM())[Store.CHUNKS][2].chunk_id

    llm1 = CountingLLM()
    orig_exec = TranslatorNode.exec_async

    async def crash_on_chunk(self, item):
        if item["chunk_id"] == crash_on:
            raise RuntimeError("mid-node kill")
        return await orig_exec(self, item)

    monkeypatch.setattr(TranslatorNode, "exec_async", crash_on_chunk)
    with pytest.raises(RuntimeError, match="mid-node kill"):
        _run(settings, prompts, profile, llm1)
    monkeypatch.undo()

    svc = CheckpointService(settings, profile)
    journaled = {e["key"] for e in svc.load_journal(STEP_TRANSLATOR)}
    assert crash_on not in journaled, "the in-flight chunk was not journaled"
    assert journaled <= {c.chunk_id for c in svc.load()[Store.CHUNKS]}
    assert len(journaled) >= 1

    llm2 = CountingLLM()
    shared = _run(settings, prompts, profile, llm2)
    n_chunks = len(shared[Store.CHUNKS])
    # only the UN-journaled chunks are translated again — zero repeats
    assert llm2.translate_calls == n_chunks - len(journaled)
    assert all(c.translation.strip() for c in shared[Store.CHUNKS])
    assert shared[Store.RUN_REPORT]["resumed"] is True


def test_hard_kill_mid_node_then_resume(settings, prompts, profile, tmp_path):
    """A subprocess runs the pipeline and os._exit(9)s (SIGKILL-style: no
    unwinding, no cleanup) mid-translation. The fsynced journal must
    survive, and the resumed run must not repeat those chunks."""
    # probe run (separate output dir) to learn the deterministic chunk order
    probe = settings.model_copy(deep=True)
    probe.output.dir = tmp_path / "probe"
    crash_on = _run(probe, prompts, profile, CountingLLM())[Store.CHUNKS][2].chunk_id

    runner = tmp_path / "crash_runner.py"
    runner.write_text(
        "import asyncio, os\n"
        "from pathlib import Path\n"
        "from tafsir_flow.flow import run_pipeline\n"
        "from tafsir_flow.nodes.translate import TranslatorNode\n"
        "from tafsir_flow.services.llm import LLMService\n"
        "from tafsir_flow.services.prompts import PromptLibrary\n"
        "from tafsir_flow.settings import TafsirFlowSettings, load_profile\n"
        f"root = Path({str(ROOT)!r})\n"
        "cfg = TafsirFlowSettings.load(root / 'config' / 'pipeline.yaml', root=root)\n"
        f"cfg.output.dir = Path({str(settings.output.dir)!r})\n"
        f"cfg.output.translated_source_name = {settings.output.translated_source_name!r}\n"
        "orig = TranslatorNode.exec_async\n"
        f"crash_on = {crash_on!r}\n"
        f"journal = Path({str(settings.checkpoint_dir)!r}) / 'journal' / 'translator.jsonl'\n"
        "async def crashing(self, item):\n"
        "    if item['chunk_id'] == crash_on:\n"
        "        # hard kill only AFTER other items' fsynced entries are durable,\n"
        "        # so the test proves the journal survives SIGKILL-style death\n"
        "        while True:\n"
        "            await asyncio.sleep(0.02)\n"
        "            text = journal.read_text(encoding='utf-8') if journal.exists() else ''\n"
        "            if len(text.splitlines()) >= 2:\n"
        "                os._exit(9)\n"
        "    return await orig(self, item)\n"
        "TranslatorNode.exec_async = crashing\n"
        "llm = LLMService(echo=True)\n"
        "prompts = PromptLibrary(root / 'prompts')\n"
        "profile = load_profile(root / 'profiles', 'en')\n"
        "asyncio.run(run_pipeline(cfg, llm, prompts, profile))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(runner)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 9, f"runner should have hard-killed: {proc.stderr[-500:]}"

    svc = CheckpointService(settings, profile)
    journaled = {e["key"] for e in svc.load_journal(STEP_TRANSLATOR)}
    assert crash_on not in journaled, "the in-flight chunk was not journaled"
    assert len(journaled) >= 1, "the fsynced journal survived the hard kill"

    llm2 = CountingLLM()
    shared = _run(settings, prompts, profile, llm2)
    n_chunks = len(shared[Store.CHUNKS])
    assert llm2.translate_calls == n_chunks - len(journaled), "no chunk translated twice"
    assert all(c.translation.strip() for c in shared[Store.CHUNKS])
    assert shared[Store.RUN_REPORT]["resumed"] is True
