"""Sanity checks, language check, joining without spaces, profile validation."""

from __future__ import annotations

import asyncio

import pytest
from lingua import Language

from tafsir_flow.flow import run_pipeline
from tafsir_flow.llm import EchoLLM
from tafsir_flow.nodes.check import _target_language, sanity_problems
from tafsir_flow.passages import join_translation
from tafsir_flow.schemas import Chunk, TafsirTranslation
from tafsir_flow.settings import load_profile
from tafsir_flow.store import Store

ARABIC = "قال ابن عباس: هذا يعني جميع الناس، والله أعلم. " * 8
ENGLISH = (
    "Ibn Abbas said: this refers to all people. ﴿الحمد لله رب العالمين﴾ means praise "
    "belongs to Allah, Lord of the worlds; the correct view is that it is general (عام). "
) * 3
CHINESE = (
    "伊本·阿拔斯说：这是指所有的人。﴿الحمد لله رب العالمين﴾ "
    "意为一切赞颂全归真主，众世界的主。"
) * 4


def _chunk(text: str, translation: str, index: int = 0) -> Chunk:
    return Chunk(chunk_id=f"p#c{index}", passage_id="p", index=index, text=text,
                 translation=translation)


def _kinds(problems):
    return [(p.kind, p.severity) for p in problems]


EN = Language.ENGLISH


def test_clean_translation_has_no_problems():
    assert sanity_problems(_chunk(ARABIC, ENGLISH), EN) == []


def test_empty_translation():
    assert _kinds(sanity_problems(_chunk(ARABIC, "  "), EN)) == [("structure", "major")]


def test_leaked_prompt_text():
    problems = sanity_problems(_chunk(ARABIC, ENGLISH + "\n</tafsir>"), EN)
    assert _kinds(problems) == [("structure", "major")]
    assert problems[0].quote == "</tafsir>"


def test_collapsed_paragraphs_are_major():
    source = "\n\n".join([ARABIC] * 3)
    assert _kinds(sanity_problems(_chunk(source, ENGLISH), EN)) == [("structure", "major")]
    kept = "\n\n".join([ENGLISH] * 3)
    assert sanity_problems(_chunk(source, kept), EN) == []


def test_lost_heading_is_minor():
    source = "### باب\n\n" + ARABIC
    assert _kinds(sanity_problems(_chunk(source, ENGLISH), EN)) == [("structure", "minor")]
    assert sanity_problems(_chunk(source, "### Chapter\n\n" + ENGLISH), EN) == []


def test_untranslated_arabic_is_the_wrong_language():
    problems = sanity_problems(_chunk(ARABIC, ARABIC), EN)
    assert _kinds(problems) == [("language", "major")]
    assert "Arabic" in problems[0].explanation


# A real Gemini translation that lingua read as Tagalog before the
# parenthesized transliterations were dropped from the language check.
TRANSLITERATED = (
    "The All-Merciful (al-Raḥmān) and the Ever-Merciful (al-Raḥīm) are two of the Names "
    "of God, exalted is He (asmāʾ Allāh taʿālā), that point to His vast mercy, which "
    "encompasses all things. Thus, the All-Merciful is the possessor of general mercy "
    "(al-raḥma al-ʿāmma), which reaches all created beings in their entirety, and the "
    "Ever-Merciful is the possessor of special mercy (al-raḥma al-khāṣṣa), which reaches "
    "the believers."
)


def test_parenthesized_transliteration_does_not_change_the_language():
    assert sanity_problems(_chunk(ARABIC, TRANSLITERATED), EN) == []
    tr = _target_language("tr")
    assert _kinds(sanity_problems(_chunk(ARABIC, TRANSLITERATED), tr)) == [
        ("language", "major")
    ]


def test_chinese_target_is_recognised():
    zh = _target_language("zh")
    assert sanity_problems(_chunk(ARABIC, CHINESE), zh) == []
    assert _kinds(sanity_problems(_chunk(ARABIC, ENGLISH), zh)) == [("language", "major")]


def test_short_text_and_unknown_language_skip_the_language_check():
    assert sanity_problems(_chunk("نص", "نص قصير"), EN) == []
    assert _target_language("pt-BR") == Language.PORTUGUESE
    assert _target_language("xx") is None
    assert sanity_problems(_chunk(ARABIC, ARABIC), None) == []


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
