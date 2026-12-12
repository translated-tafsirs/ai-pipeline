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


def test_glossary_step_keeps_only_terms_that_are_in_the_text():
    from tafsir_flow.nodes.glossary import terms_in_text

    text = "مالك يوم الدين أي مالك يوم القيامة. وفي هذا توفيق بين الدين والدنيا."
    proposed = ["مالك يوم الدين", "يوم الدين", "توحيد", "الضالون"]
    kept = terms_in_text([TermPair(arabic=a, translation="x") for a in proposed], text)
    # a term inside a longer one is kept; one the model associated (توحيد for
    # توفيق) or that is not in the passage is dropped
    assert [t.arabic for t in kept] == ["مالك يوم الدين", "يوم الدين"]
