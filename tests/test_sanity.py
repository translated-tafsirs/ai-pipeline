"""Sanity checks, joining without spaces, profile validation."""

from __future__ import annotations

import asyncio

import pytest

from tafsir_flow.flow import run_pipeline
from tafsir_flow.llm import EchoLLM
from tafsir_flow.nodes.check import sanity_problems
from tafsir_flow.passages import join_translation
from tafsir_flow.schemas import Chunk, TafsirTranslation
from tafsir_flow.settings import load_profile
from tafsir_flow.store import Store

ARABIC = "قال ابن عباس: هذا يعني جميع الناس، والله أعلم. " * 8
ENGLISH = (
    "Ibn Abbas said: this refers to all people. ﴿الحمد لله رب العالمين﴾ means praise "
    "belongs to Allah, Lord of the worlds; the correct view is that it is general (عام). "
) * 3

def _chunk(text: str, translation: str, index: int = 0) -> Chunk:
    return Chunk(chunk_id=f"p#c{index}", passage_id="p", index=index, text=text,
                 translation=translation)


def _kinds(problems):
    return [(p.kind, p.severity) for p in problems]




def test_clean_translation_has_no_problems():
    assert sanity_problems(_chunk(ARABIC, ENGLISH)) == []


def test_empty_translation():
    assert _kinds(sanity_problems(_chunk(ARABIC, "  "))) == [("structure", "major")]


def test_leaked_prompt_text():
    problems = sanity_problems(_chunk(ARABIC, ENGLISH + "\n</tafsir>"))
    assert _kinds(problems) == [("structure", "major")]
    assert problems[0].quote == "</tafsir>"


def test_collapsed_paragraphs_are_major():
    source = "\n\n".join([ARABIC] * 3)
    assert _kinds(sanity_problems(_chunk(source, ENGLISH))) == [("structure", "major")]
    kept = "\n\n".join([ENGLISH] * 3)
    assert sanity_problems(_chunk(source, kept)) == []


def test_lost_heading_is_minor():
    source = "### باب\n\n" + ARABIC
    assert _kinds(sanity_problems(_chunk(source, ENGLISH))) == [("structure", "minor")]
    assert sanity_problems(_chunk(source, "### Chapter\n\n" + ENGLISH)) == []


class LeakyLLM(EchoLLM):
    """Echo LLM whose translator leaks a prompt tag into every translation."""

    async def structured(self, spec, prompt, response_model):
        result = await super().structured(spec, prompt, response_model)
        if response_model is TafsirTranslation:
            result.translation += "\n</tafsir>"
        return result


def test_sanity_problems_reach_the_review_loop(settings, prompts, profile):
    settings.review.max_iterations = 1
    shared = asyncio.run(run_pipeline(settings, LeakyLLM(), prompts, profile))
    sanity = shared[Store.PROBLEMS][Store.SANITY]
    assert sanity and all(p.quote == "</tafsir>" for p in sanity)
    # the echo reviewer keeps the text, so the problem stays open and is reported
    assert shared[Store.RUN_REPORT]["passages_needing_review"] == len(shared[Store.PASSAGES])


# --- joining translations ---------------------------------------------------


def test_join_without_spaces_for_chinese_and_japanese():
    zh = [_chunk("أول. ", "真主是至仁至慈的。", 0), _chunk("ثان.", "这节经文说明了慈悯。", 1)]
    assert join_translation(zh) == "真主是至仁至慈的。这节经文说明了慈悯。"
    ja = [_chunk("أول. ", "アッラーは慈悲深い。", 0), _chunk("ثان.", "この節は説明する。", 1)]
    assert join_translation(ja) == "アッラーは慈悲深い。この節は説明する。"


def test_join_keeps_spaces_for_spaced_scripts():
    for first, second in [("One.", "Two."), ("한 문장.", "두 문장."), ("ایک۔", "دو۔")]:
        chunks = [_chunk("أول. ", first, 0), _chunk("ثان.", second, 1)]
        assert join_translation(chunks) == f"{first} {second}"


# --- profile validation -----------------------------------------------------


def test_profile_missing_keys_fail_at_load(tmp_path):
    (tmp_path / "zh.yaml").write_text("code: zh\nname: Chinese\n", encoding="utf-8")
    with pytest.raises(ValueError, match="register"):
        load_profile(tmp_path, "zh")


def test_terminology_check_leaves_a_term_the_translator_marked_uncertain():
    # باب is "chapter" in a heading, but مِنْ بَابِ الْمُلْك is "from the sense
    # of kingship": the translator records the deviation for the reviewer.
    from tafsir_flow.glossary_file import GlossaryFile
    from tafsir_flow.nodes.check import TerminologyCheckNode
    from tafsir_flow.schemas import TermPair, Uncertainty

    glossary = GlossaryFile(language="en")
    glossary.add([TermPair(arabic="باب", translation="chapter")], "book")

    def chunk(uncertainties):
        return Chunk(chunk_id="p#c0", passage_id="p", index=0,
                     text="فهو من باب الملك", translation="it is from the sense of kingship",
                     uncertainties=uncertainties)

    def problems(c):
        node = TerminologyCheckNode()
        return asyncio.run(node.exec_async({"chunks": [c], "glossary": glossary}))

    assert [p.kind for p in problems(chunk([]))] == ["terminology"]
    marked = Uncertainty(arabic="من باب الملك", rendering="from the sense of kingship",
                         reason="glossary \"chapter\" does not fit")
    assert problems(chunk([marked])) == []
    # An uncertainty about another word of the phrase does not excuse it.
    other = Uncertainty(arabic="من باب الملك", rendering="kingship",
                        reason="الملك may be kingship or possession")
    assert [p.kind for p in problems(chunk([other]))] == ["terminology"]


def test_meaning_in_parentheses_after_a_word_is_a_problem():
    glossed = "Muhammed dedi ki: *gışâve* (perde), yani örtü."
    assert _kinds(sanity_problems(_chunk(ARABIC, glossed))) == [("style", "major")]
    assert sanity_problems(_chunk(ARABIC, "Muhammed dedi ki: *gışâve*, yani örtü.")) == []
    assert sanity_problems(_chunk(ARABIC, "He said: *alif lām mīm* (fol. 4) and more.")) == []


def test_a_term_inside_an_honorific_is_not_looked_for():
    from tafsir_flow.nodes.check import without_phrases

    text = "عَنْ رَسُولِ اللَّهِ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ أنه قال ﷺ"
    stripped = without_phrases(text, ["صلى الله عليه وسلم", "ﷺ"])
    assert "صَلَّى" not in stripped and "ﷺ" not in stripped and "رَسُولِ اللَّهِ" in stripped
    assert without_phrases("قال الله", ["صلى الله عليه وسلم"]) == "قال الله"
