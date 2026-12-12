"""Arabic primitives: digit folding, verse refs, term matching."""

from tafsir_flow import arabic


def test_normalize_digits_folds_arabic_and_persian():
    assert arabic.normalize_digits("في عام ٧٠ و ۱۲") == "في عام 70 و 12"


def test_verse_refs_are_atomic():
    refs = arabic.extract_verse_refs("ذكر في 2:255 وقيل 3:7.")
    assert refs == ["2:255", "3:7"]


def test_verse_refs_ignore_timestamps_and_chains():
    # "12:34:56" must not match; the look-ahead blocks the first colon match
    assert arabic.extract_verse_refs("at 16:30:00 sharp") == []
    # plain digit runs are not refs
    assert arabic.extract_verse_refs("the year 1445 had 300 days") == []


def test_digits_exclude_verse_ref_digits():
    # 2 and 255 belong to the ref, 70 is a bare number
    assert arabic.extract_digits("في 2:255 عن ٧٠ رجلاً") == [70]


def test_normalize_term_strips_diacritics_and_folds():
    assert arabic.normalize_term("مُحَمَّدٌ") == "محمد"
    assert arabic.normalize_term("AL-ʿILM") == "al-ʿilm"


def test_contains_term_matches_across_orthographies():
    assert arabic.contains_term("قال مُوسَىٰ لموسى", "موسى")
    assert not arabic.contains_term("قال عيسى", "موسى")


def test_contains_term_ignores_a_leading_article():
    assert arabic.contains_term("Allah's prophets and martyrs", "the prophets")
    assert arabic.contains_term("He is All-Merciful", "the All-Merciful")
    assert arabic.contains_term("the", "the")  # an article alone is still matched as itself
    assert not arabic.contains_term("the prophets", "the martyrs")


def test_contains_term_ignores_transliteration_marks():
    assert arabic.contains_term("its tafsir according to this reading", "tafsīr")
    assert arabic.contains_term("with a fatha on the kaf", "fatḥa")
    assert arabic.contains_term("Abd Allah ibn Masud said", "ʿAbd Allāh ibn Masʿūd")
    assert not arabic.contains_term("its tafsir", "tawḥīd")
    assert arabic.contains_term("قال مُحَمَّد", "محمد")  # Arabic still matches as before


def test_contains_term_accepts_a_suffix_that_changes_the_last_letter():
    assert arabic.contains_term("Bu, inkârlarının karşılığıdır.", "karşılık")
    assert arabic.contains_term("the prophecies of old", "prophecy")
    assert not arabic.contains_term("karşı durdu", "karşılık")
    assert not arabic.contains_term("the dog", "dot")  # short terms stay exact
