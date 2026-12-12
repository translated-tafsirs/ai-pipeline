"""The persistent glossary: file rules, batching, and the GlossaryNode in
the real graph with a scripted LLM that proposes terms."""

from __future__ import annotations

import asyncio
import json

import pytest

from tafsir_flow.flow import run_pipeline
from tafsir_flow.glossary_file import GlossaryError, GlossaryFile
from tafsir_flow.llm import EchoLLM, _tafsir_source
from tafsir_flow.nodes.glossary import make_batches
from tafsir_flow.schemas import (
    Chunk,
    FoundTerms,
    Sense,
    TafsirTranslation,
    TermDecision,
    TermDecisions,
    TermPair,
)
from tafsir_flow.store import Store

# ------------------------------------------------------------ the file


def test_add_is_add_only_and_merges_diacritic_variants():
    g = GlossaryFile(language="en")
    assert g.add([TermPair(arabic="الرَّحْمَن", translation="the Most Merciful")], "a") == 1
    # same term without diacritics, different proposed translation: ignored
    assert g.add([TermPair(arabic="الرحمن", translation="the Compassionate")], "b") == 0
    (entry,) = g.entries.values()
    assert entry.translations == ["the Most Merciful"]
    assert entry.sources == ["a", "b"]


def test_add_skips_empty_terms():
    g = GlossaryFile(language="en")
    assert g.add([TermPair(arabic=" ", translation="x"), TermPair(arabic="س", translation="")],
                 "a") == 0


def test_relevant_returns_only_terms_in_the_text_and_skips_ignored():
    g = GlossaryFile(language="en")
    g.add([TermPair(arabic="موسى", translation="Moses"),
           TermPair(arabic="فرعون", translation="Pharaoh"),
           TermPair(arabic="مصر", translation="Egypt")], "a")
    g.entries["مصر"].ignore = True
    assert g.relevant("وقال مُوسَى لفرعون في مصر") == {"فرعون": "Pharaoh", "موسى": "Moses"}
    assert len(g) == 2


def test_save_load_roundtrip_is_pretty_and_sorted(tmp_path):
    path = tmp_path / "glossary" / "en.json"
    g = GlossaryFile(language="en")
    g.add([TermPair(arabic="موسى", translation="Moses"),
           TermPair(arabic="ابراهيم", translation="Abraham")], "a")
    g.save(path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("{\n  ") and "موسى" in text  # indented, not \u-escaped
    assert list(json.loads(text)["entries"]) == sorted(g.entries)
    assert GlossaryFile.load(path, "en").model_dump() == g.model_dump()


def test_missing_file_is_an_empty_glossary(tmp_path):
    assert len(GlossaryFile.load(tmp_path / "none.json", "en")) == 0


def test_unreadable_file_is_an_error_and_is_not_overwritten(tmp_path):
    path = tmp_path / "en.json"
    path.write_text("{ broken", encoding="utf-8")
    with pytest.raises(GlossaryError, match="never overwritten"):
        GlossaryFile.load(path, "en")
    assert path.read_text(encoding="utf-8") == "{ broken"


def test_wrong_language_file_is_an_error(tmp_path):
    path = tmp_path / "g.json"
    GlossaryFile(language="tr").save(path)
    with pytest.raises(GlossaryError, match="'tr' glossary"):
        GlossaryFile.load(path, "en")


def test_hand_edits_with_extra_fields_still_load(tmp_path):
    path = tmp_path / "en.json"
    path.write_text(json.dumps({
        "version": 1, "language": "en", "reviewed_by": "someone",
        "entries": {"موسى": {"arabic": "موسى", "translation": "Mūsā", "status": "checked"}},
    }, ensure_ascii=False), encoding="utf-8")
    assert GlossaryFile.load(path, "en").relevant("موسى") == {"موسى": "Mūsā"}


# ------------------------------------------------------------ batching


def _chunk(passage: str, i: int, size: int) -> Chunk:
    return Chunk(chunk_id=f"{passage}#c{i}", passage_id=passage, index=i, text="س" * size,
                 context_ref=passage)


def test_batches_never_cross_passages_and_respect_the_size():
    chunks = [_chunk("p1", 0, 400), _chunk("p1", 1, 400), _chunk("p1", 2, 400),
              _chunk("p2", 0, 100)]
    batches = make_batches(chunks, batch_chars=900)
    assert [b.batch_id for b in batches] == ["p1#c0..p1#c1", "p1#c2..p1#c2", "p2#c0..p2#c0"]


# ------------------------------------------------------------ in the graph


TERMS = {
    "الرحمن": "the Most Merciful",
    "مالك يوم الدين": "Master of the Day of Judgment",
    "الصراط المستقيم": "the Straight Path",
}


class TermLLM(EchoLLM):
    """Echo LLM whose glossary step 'finds' the TERMS present in its batch
    and decides them as TERMS says."""

    def __init__(self) -> None:
        super().__init__()
        self.glossary_calls = 0
        self.decide_prompts: list[str] = []
        self.translator_prompts: list[str] = []

    async def structured(self, spec, prompt, response_model):
        if response_model is FoundTerms:
            self.glossary_calls += 1
            text = _tafsir_source(prompt)
            return FoundTerms(terms=[ar for ar in TERMS if ar in text])
        if response_model is TermDecisions:
            self.glossary_calls += 1
            self.decide_prompts.append(prompt)
            return TermDecisions(terms=[
                TermDecision(arabic=ar, senses=[Sense(translation=tr)])
                for ar, tr in TERMS.items() if f'arabic="{ar}"' in prompt
            ])
        if response_model is TafsirTranslation:
            self.translator_prompts.append(prompt)
        return await super().structured(spec, prompt, response_model)


def _run(settings, prompts, profile, llm):
    return asyncio.run(run_pipeline(settings, llm, prompts, profile))


def test_glossary_is_built_saved_and_used_by_the_translator(settings, prompts, profile):
    llm = TermLLM()
    shared = _run(settings, prompts, profile, llm)

    path = settings.output.dir / "glossary" / "en.json"
    saved = GlossaryFile.load(path, "en")
    assert {e.arabic for e in saved.entries.values()} == set(TERMS)
    assert all(e.sources == ["sample_tafsir"] for e in saved.entries.values())
    assert shared[Store.RUN_REPORT]["glossary_terms_added"] == 3
    # the translator sees exactly its own chunk's terms
    fatiha_4 = next(p for p in llm.translator_prompts if "مالك يوم الدين أي" in p)
    assert "مالك يوم الدين → Master of the Day of Judgment" in fatiha_4
    assert "the Straight Path" not in fatiha_4


def test_second_run_reads_the_file_and_pays_for_nothing(settings, prompts, profile):
    _run(settings, prompts, profile, TermLLM())
    llm = TermLLM()
    shared = _run(settings, prompts, profile, llm)
    # the known-terms list grew, but it is not part of the cache key
    assert llm.glossary_calls == 0
    assert shared[Store.RUN_REPORT]["glossary_terms_added"] == 0
    assert len(shared[Store.GLOSSARY]) == 3


def test_hand_edit_is_kept_and_retranslates_only_affected_chunks(settings, prompts, profile):
    _run(settings, prompts, profile, TermLLM())
    path = settings.output.dir / "glossary" / "en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["entries"]["الصراط المستقيم"]["senses"][0]["translation"] = "the Upright Path"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    llm = TermLLM()
    shared = _run(settings, prompts, profile, llm)
    assert shared[Store.GLOSSARY].relevant("الصراط المستقيم") == {
        "الصراط المستقيم": "the Upright Path"
    }
    affected = [c for c in shared[Store.CHUNKS] if "الصراط المستقيم" in c.text]
    assert len(llm.translator_prompts) == len(affected) >= 1
    assert all("the Upright Path" in p for p in llm.translator_prompts)


def test_ignored_term_is_not_added_back(settings, prompts, profile):
    _run(settings, prompts, profile, TermLLM())
    path = settings.output.dir / "glossary" / "en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["entries"]["الرحمن"]["ignore"] = True
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    shared = _run(settings, prompts, profile, TermLLM())
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["entries"]["الرحمن"]["ignore"] is True
    assert "الرحمن" not in shared[Store.GLOSSARY].relevant("الرحمن")


def test_profile_fixed_renderings_join_the_glossary(settings, prompts, profile):
    fixed = {"الرحيم": "Ever-Merciful", "توحيد": "tawḥīd"}
    llm = TermLLM()
    shared = _run(settings, prompts, profile | {"fixed": fixed}, llm)

    saved = GlossaryFile.load(settings.output.dir / "glossary" / "en.json", "en")
    assert saved.relevant("الرحيم") == {"الرحيم": "Ever-Merciful"}
    assert shared[Store.GLOSSARY].relevant("التوحيد") == {"توحيد": "tawḥīd"}
    # a prompt sees a fixed term only where its word occurs: توحيد is in no passage
    assert not any("tawḥīd" in p for p in llm.translator_prompts)
    fatiha_3 = next(p for p in llm.translator_prompts if "الرحمن والرحيم اسمان" in p)
    assert "الرحيم → Ever-Merciful" in fatiha_3


def test_glossary_file_entry_wins_over_profile_fixed(settings, prompts, profile):
    path = settings.output.dir / "glossary" / "en.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    edited = GlossaryFile(language="en")
    edited.add([TermPair(arabic="الرحيم", translation="Most Merciful")], source="reviewer")
    edited.save(path)

    shared = _run(settings, prompts, profile | {"fixed": {"الرحيم": "Ever-Merciful"}}, TermLLM())
    assert shared[Store.GLOSSARY].relevant("الرحيم") == {"الرحيم": "Most Merciful"}


def test_disabled_glossary_makes_no_calls_but_keeps_fixed_and_existing_terms(
    settings, prompts, profile
):
    _run(settings, prompts, profile, TermLLM())  # an earlier run's glossary file
    settings.glossary.enabled = False
    fixed = {"الرحيم": "Ever-Merciful"}
    llm = TermLLM()
    shared = _run(settings, prompts, profile | {"fixed": fixed}, llm)

    assert llm.glossary_calls == 0
    assert shared[Store.RUN_REPORT]["glossary_terms_added"] == 0
    fatiha_3 = next(p for p in llm.translator_prompts if "الرحمن والرحيم اسمان" in p)
    assert "الرحيم → Ever-Merciful" in fatiha_3  # the profile's fixed term
    assert "الرحمن → " in fatiha_3  # an entry already in the file


def test_disabled_glossary_without_a_file_uses_only_fixed_terms(settings, prompts, profile):
    settings.glossary.enabled = False
    llm = TermLLM()
    shared = _run(settings, prompts, profile | {"fixed": {"الرحيم": "Ever-Merciful"}}, llm)
    assert llm.glossary_calls == 0
    assert {e.arabic for e in shared[Store.GLOSSARY].entries.values()} == {"الرحيم"}
