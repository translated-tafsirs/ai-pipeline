"""Glossary terms are found by lemma (CAMeL Tools), not by substring.

Each case is one measured on Ibn Kathir, where substring matching was wrong.
"""

from __future__ import annotations

import pytest

from tafsir_flow.glossary_file import GlossaryFile
from tafsir_flow.schemas import TermPair
from tafsir_flow.term_match import TermIndex


def found(term: str, text: str) -> bool:
    return bool(TermIndex({"t": term}).find(text))


@pytest.mark.parametrize(
    ("term", "text"),
    [
        ("حد", "حدثنا أبو بكر عن واحد منهم"),  # inside other words
        ("حد", "ولم يكن له كفوا أحد"),  # أحد is "one", not أَ + حَدّ
        ("علم", "والله أعلم بما يعلمون"),  # verbs and the elative
        ("علم", "قال العلماء"),  # a different lemma (عالِم)
        ("دين", "خرج إلى المدينة ومعه دينار"),
        ("رب", "قالت العرب في أربعة"),
        ("شرك", "قاتلوا المشركين ولا يشرك"),
        ("حج", "والذين يحجون البيت"),  # verb, not the noun
        ("فقه", "ووافقه الفقهاء"),
        ("ربا", "اتخذوا أحبارهم ورهبانهم أربابا"),  # رِبا, not رَبّ
        ("نار", "أعطاه دينارا"),
    ],
)
def test_short_terms_no_longer_match_inside_other_words(term, text):
    assert not found(term, text)


@pytest.mark.parametrize(
    ("term", "text"),
    [
        ("علم", "وفوق كل ذي علم عليم، وطلب العلم بعلمه"),
        ("حد", "وتلك حدود الله"),
        ("دين", "لكم دينكم ولي دين"),
        ("رب", "الحمد لله رب العالمين"),
        ("نبي", "وقتلهم الأنبياء بغير حق"),  # broken plural
        ("حق", "وقل جاء الحق"),
        ("حق", "وعدا حقا"),  # accusative
        ("إله", "لا إله إلا هو"),
        ("الصلاة", "وأقيموا الصلاة"),
        ("الصلاة", "واستعينوا بالصبر والصلاة"),
        ("صلاة", "إن الصَّلَاةَ كانت على المؤمنين"),  # diacritics
        ("الله", "بسم ٱللَّهِ"),  # alef wasla
        ("استوى", "ثم استوى على العرش"),  # a verb term
        ("استوى", "فاستوى"),
        ("ابن عباس", "قال ابنُ عباس"),  # several words
        ("فرعون", "وقال موسى لفرعون"),
    ],
)
def test_terms_are_found_in_their_forms(term, text):
    assert found(term, text)


def test_several_words_must_be_consecutive():
    assert not found("ابن عباس", "قال ابن عمر عن عباس")


def test_longest_term_wins_where_terms_overlap():
    index = TermIndex({"long": "مصحف القرآن", "short": "القرآن"})
    assert index.find("كتب في مصحف القرآن") == {"long"}
    assert index.find("كتب في مصحف القرآن، وقرأ القرآن") == {"long", "short"}


def test_glossary_relevant_uses_lemmas_and_sees_new_terms():
    g = GlossaryFile(language="en")
    g.add([TermPair(arabic="حد", translation="legal limit")], "t")
    assert g.relevant("حدثنا أبو بكر") == {}
    assert g.relevant("تلك حدود الله") == {"حد": "legal limit"}
    g.add([TermPair(arabic="علم", translation="knowledge")], "t")  # index rebuilt
    assert g.relevant("طلب العلم") == {"علم": "knowledge"}


@pytest.mark.parametrize(
    ("term", "text", "expected"),
    [
        ("الْجَنَّة", "ادْخُلُوا الْجَنَّةَ", True),  # Paradise
        ("الْجَنَّة", "مِنَ الْجِنَّةِ وَالنَّاسِ", False),  # the jinn
        ("كاتب", "ذَلِكَ الْكِتَابُ", False),  # kitāb, not kuttāb (writers)
        ("كتاب", "ذَلِكَ الْكِتَابُ", True),
        ("سُنَّة", "فِي سَنَةٍ", False),  # a year
        ("سُنَّة", "وَجعله سُنَّةً", True),
        ("سنة", "فِي سَنَةٍ", True),  # an unvowelled term keeps both readings
        ("مالك", "مَالِكِ يَوْمِ الدِّينِ", True),
        ("الصلاة", "وَيُقِيمُونَ الصَّلَاةَ", True),  # marks CAMeL leaves implicit
    ],
)
def test_vowel_marks_narrow_the_readings(term, text, expected):
    assert found(term, text) is expected


def test_article_term_is_read_as_a_noun():
    # الجنة's only reading WITH ال is the verb أَلْجَنَه + pronoun
    assert found("الجنة", "ادخلوا الجنة")


@pytest.mark.parametrize(
    ("term", "noun"),
    [
        ("آمنُوا", False), ("الَّذين", False), ("الَّذِينَ كَفَرُوا", False),
        ("الْجَنَّة", True), ("حُرُوف الْمُعْجَم", True), ("قَتَادَةَ", True),  # unknown name
        ("بَحْرٌ السَّقَّاءُ", True), ("أَبُو أُمَيَّةَ بْنُ يَعْلَى", True),  # verb-shaped name part
    ],
)
def test_only_noun_phrases_are_terms(term, noun):
    from tafsir_flow.term_match import is_noun_phrase

    assert is_noun_phrase(term) is noun


def test_glossary_step_vets_the_models_terms():
    from tafsir_flow.nodes.glossary import vet_terms

    text = (
        "مالك يوم الدين أي مالك يوم القيامة. وفي هذا توفيق بين الدين والدنيا. "
        "ويقيمون الصلاة والذين آمنوا"
    )
    proposed = {
        "مالك يوم الدين": "Master of the Day of Judgment",
        "يوم الدين": "Day of Judgment",  # inside a longer term: kept
        "توحيد": "tawḥīd",  # associated with توفيق, not in the text
        "الضالون": "those astray",  # not in the passage
        "آمنوا": "believed",  # a verb
        "الذين": "those who",  # a relative pronoun
        "الصلاة": "prayer (ṣalāh)",  # gloss in parentheses
    }
    kept = vet_terms([TermPair(arabic=a, translation=t) for a, t in proposed.items()], text)
    assert {t.arabic: t.translation for t in kept} == {
        "مالك يوم الدين": "Master of the Day of Judgment",
        "يوم الدين": "Day of Judgment",
        "الصلاة": "prayer",
    }


def test_same_lemmas_are_one_glossary_entry():
    g = GlossaryFile(language="en")
    g.add([TermPair(arabic="إيمان", translation="īmān")], "profile")
    added = g.add([TermPair(arabic="الْإِيمَان", translation="belief"),
                   TermPair(arabic="الإسلام", translation="Islam")], "book")
    assert added == 1
    assert g.relevant("وأظهروا الإيمان") == {"إيمان": "īmān"}
    assert g.entries["إيمان"].sources == ["profile", "book"]


def test_case_forms_with_different_vowels_are_one_glossary_entry():
    # Measured on Ibn Abi Zamanin: the vowelled nominative has fewer
    # readings than the genitive, so their lemma sets differed.
    g = GlossaryFile(language="en")
    g.add([TermPair(arabic="الْمُؤْمِنُونَ", translation="believers")], "book")
    assert g.add([TermPair(arabic="الْمُؤْمنِينَ", translation="the believers")], "book") == 0


def test_equal_matches_resolve_the_same_way_every_time():
    # Two terms on the same words: the choice must not follow set order,
    # which changes between runs, because it is part of the prompt.
    index = TermIndex({"b": "المؤمنين", "a": "الْمُؤْمِنُونَ"})
    assert index.find("وما هم بالمؤمنين") == {"a"}
