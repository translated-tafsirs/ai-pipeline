"""Glossary terms with several senses, and the book-level decision step.

باب is "chapter" in a heading and "category" in من باب; the decision is made
once, from places across the whole run, and the translator picks a sense.
"""

from __future__ import annotations

import asyncio
import json

from tafsir_flow.flow import run_pipeline
from tafsir_flow.glossary_file import GlossaryFile
from tafsir_flow.llm import EchoLLM, _tafsir_source
from tafsir_flow.nodes.check import TerminologyCheckNode
from tafsir_flow.nodes.glossary import candidates, fixed_senses, spread, vet_decisions
from tafsir_flow.schemas import (
    Chunk,
    FoundTerms,
    Sense,
    TermDecision,
    TermDecisions,
    TermPair,
)
from tafsir_flow.store import Store

BAB = [Sense(translation="chapter", when="a heading"),
       Sense(translation="category", when="من باب: of the kind of")]


def bab_glossary() -> GlossaryFile:
    g = GlossaryFile(language="en")
    g.add_term("باب", BAB, "book")
    return g


# ------------------------------------------------------------ the file


def test_a_version_1_entry_is_one_sense_and_is_saved_as_version_2(tmp_path):
    path = tmp_path / "en.json"
    path.write_text(json.dumps({
        "version": 1, "language": "en",
        "entries": {"موسى": {"arabic": "موسى", "translation": "Moses"}},
    }, ensure_ascii=False), encoding="utf-8")
    g = GlossaryFile.load(path, "en")
    assert g.entries["موسى"].translations == ["Moses"]
    g.save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 2
    assert saved["entries"]["موسى"]["senses"] == [{"translation": "Moses", "when": ""}]
    assert "translation" not in saved["entries"]["موسى"]


def test_a_prompt_shows_every_sense_with_when_it_applies():
    g = bab_glossary()
    assert g.relevant("فهو من باب الملك") == {
        "باب": "chapter (a heading) | category (من باب: of the kind of)"
    }


def test_a_one_sense_term_shows_just_its_translation():
    g = GlossaryFile(language="en")
    g.add_term("موسى", [Sense(translation="Moses", when="always")], "book")
    assert g.relevant("قال موسى") == {"موسى": "Moses"}


def test_profile_fixed_entries_may_list_senses():
    profile = {"fixed": {"الله": "Allah", "سنة": [
        {"translation": "sunnah", "when": "the Prophet's practice"},
        {"translation": "year", "when": "a period of time"},
    ]}}
    senses = fixed_senses(profile)
    assert senses["الله"] == [Sense(translation="Allah")]
    assert [s.translation for s in senses["سنة"]] == ["sunnah", "year"]


# ------------------------------------------------------------ the check


def _problems(glossary, translation, uncertainties=()):
    chunk = Chunk(chunk_id="p#c0", passage_id="p", index=0, text="فهو من باب الملك",
                  translation=translation, uncertainties=list(uncertainties))
    node = TerminologyCheckNode()
    return asyncio.run(node.exec_async({"chunks": [chunk], "glossary": glossary}))


def test_the_terminology_check_accepts_any_sense():
    g = bab_glossary()
    assert _problems(g, "it is of the category of kingship") == []
    assert _problems(g, "it is from the chapter of kingship") == []
    (problem,) = _problems(g, "it is of the kind of kingship")
    assert "'chapter' or 'category'" in problem.explanation


# ------------------------------------------------------------ the decision step


def test_spread_keeps_first_and_last_and_is_even():
    items = [str(i) for i in range(10)]
    assert spread(items, 3) == ["0", "4", "9"]
    assert spread(items, 1) == ["0"]
    assert spread(items[:2], 5) == ["0", "1"]


def test_candidates_merge_spellings_skip_known_terms_and_collect_places():
    glossary = GlossaryFile(language="en")
    glossary.add([TermPair(arabic="الله", translation="Allah")], "profile")
    found = [["باب", "الله"], ["الْبَاب", "الدين"]]
    texts = ["باب ما جاء في التفسير", "فهو من باب الملك", "مالك يوم الدين"]
    (bab, din) = candidates(found, glossary, texts, contexts=5)
    assert bab.arabic == "باب" and bab.count == 2
    assert bab.places == ["باب ما جاء في التفسير", "فهو من باب الملك"]
    assert din.arabic == "الدين" and din.count == 1


def test_decisions_are_vetted():
    group = candidates([["باب", "الملك", "الصلاة"]], GlossaryFile(language="en"),
                       ["فهو من باب الملك", "ويقيمون الصلاة"], contexts=3)
    decisions = [
        TermDecision(arabic="البَاب", senses=BAB),  # another spelling of an asked term
        TermDecision(arabic="الملك", is_term=False, senses=[Sense(translation="kingship")]),
        TermDecision(arabic="الصلاة", senses=[Sense(translation="prayer (ṣalāh)")]),
        TermDecision(arabic="الزكاة", senses=[Sense(translation="zakāh")]),  # not asked
    ]
    vetted = dict(vet_decisions(decisions, group))
    assert list(vetted) == ["باب", "الملك", "الصلاة"]
    assert vetted["الملك"] == []  # no term: kept without senses
    assert vetted["باب"] == BAB
    assert vetted["الصلاة"] == [Sense(translation="prayer")]


class SenseLLM(EchoLLM):
    """Finds باب wherever it occurs and decides it with two senses."""

    def __init__(self) -> None:
        super().__init__()
        self.decide_prompts: list[str] = []
        self.translator_prompts: list[str] = []

    async def structured(self, spec, prompt, response_model):
        if response_model is FoundTerms:
            return FoundTerms(terms=["باب"] if "باب" in _tafsir_source(prompt) else [])
        if response_model is TermDecisions:
            self.decide_prompts.append(prompt)
            return TermDecisions(terms=[TermDecision(arabic="باب", senses=BAB)])
        if response_model.__name__ == "TafsirTranslation":
            self.translator_prompts.append(prompt)
        return await super().structured(spec, prompt, response_model)


def test_a_term_is_decided_once_from_places_in_several_passages(settings, prompts, profile,
                                                                 tmp_path):
    source = tmp_path / "sample_tafsir.json"
    source.write_text(json.dumps({
        "1:1": {"text": "<p>باب ما جاء في فضل القرآن</p>", "ayah_keys": ["1:1"]},
        "1:2": {"text": "<p>قال يحيى: فهو من باب الملك</p>", "ayah_keys": ["1:2"]},
    }, ensure_ascii=False), encoding="utf-8")
    settings.loader.tafsir_path = source
    settings.loader.script_path = None
    llm = SenseLLM()
    shared = asyncio.run(run_pipeline(settings, llm, prompts, profile))

    (decide,) = llm.decide_prompts
    assert '<term arabic="باب" occurs="2">' in decide
    assert "باب ما جاء في فضل القرآن" in decide and "فهو من باب الملك" in decide
    assert all("chapter (a heading) | category" in p for p in llm.translator_prompts)

    review = json.loads(
        (settings.output.dir / "sample_tafsir_test_en_review.json").read_text(encoding="utf-8")
    )
    choices = review["sense_choices"]
    assert [c["group_key"] for c in choices] == ["1:1", "1:2"]
    assert all(c["arabic"] == "باب" and c["used"] == [] for c in choices)  # echo: Arabic
    assert shared[Store.GLOSSARY].entries["باب"].senses == BAB


def test_candidate_places_leave_out_longer_terms():
    """al-Hasan's places are where the name stands alone: inside الحسن
    البصري the translator gets the longer term, so the decision must not
    be made from it (it would read "al-Hasan al-Basri" into every al-Hasan)."""
    glossary = GlossaryFile(language="en")
    glossary.add([TermPair(arabic="الْحَسَنِ الْبَصْرِيِّ", translation="al-Hasan al-Basri")], "t")
    texts = ["حدثنا الحسن بن دينار عن الحسن البصري قال", "قال الحسن يعني الشك"]
    found = [["الحسن", "الحسن بن دينار"], ["الحسن"]]
    by_term = {c.arabic: c for c in candidates(found, glossary, texts, contexts=5)}
    assert by_term["الحسن"].count == 1
    assert by_term["الحسن"].places == ["قال الحسن يعني الشك"]
    assert by_term["الحسن بن دينار"].count == 1


def test_term_only_inside_longer_terms_is_dropped():
    glossary = GlossaryFile(language="en")
    glossary.add([TermPair(arabic="الْحَسَنِ الْبَصْرِيِّ", translation="al-Hasan al-Basri")], "t")
    assert candidates([["الحسن"]], glossary, ["عن الحسن البصري قال"], contexts=5) == []


def test_term_that_borrows_a_longer_terms_translation_is_dropped():
    from tafsir_flow.nodes.glossary import drop_borrowed

    glossary = GlossaryFile(language="tr")
    glossary.add([TermPair(arabic="الْحَسَنِ الْبَصْرِيِّ", translation="Hasan el-Basrî")], "t")
    decided = [
        ("الحَسَن", [Sense(translation="Hasan el-Basrî")]),
        ("الحَسَن بن دينار", [Sense(translation="Hasan b. Dînâr")]),
        ("قتادة", [Sense(translation="Katâde")]),
    ]
    kept = drop_borrowed(decided, glossary)
    assert [(a, bool(senses)) for a, senses in kept] == [
        ("الحَسَن", False), ("الحَسَن بن دينار", True), ("قتادة", True)
    ]
    # a term whose own rendering differs is kept
    decided[0] = ("الحَسَن", [Sense(translation="Hasan")])
    assert [a for a, _ in drop_borrowed(decided, glossary)][0] == "الحَسَن"


def test_a_term_decided_to_be_no_term_is_not_asked_again():
    glossary = GlossaryFile(language="en")
    assert glossary.add_term("اليهود", [], "book", ignore=True)
    assert glossary.relevant("قال اليهود") == {}  # never shown to a prompt
    assert candidates([["اليهود"]], glossary, ["قال اليهود"], contexts=5) == []
