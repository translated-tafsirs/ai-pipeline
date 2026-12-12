"""Number facts + source/translation comparison."""

from tafsir_flow.nodes.check import NumberFacts, compare_numbers


def test_matching_text_has_no_problems():
    source = NumberFacts.from_text("في 2:255 عن ٧٠ رجلاً")
    target = NumberFacts.from_text("about 2:255, seventy — 70 men")
    assert compare_numbers(source, target) == []


def test_missing_verse_ref_is_reported():
    source = NumberFacts.from_text("في 2:255 و 3:7")
    target = NumberFacts.from_text("في 2:255")
    problems = compare_numbers(source, target)
    assert len(problems) == 1
    assert "3:7" in problems[0]


def test_extra_and_missing_digits_are_reported():
    source = NumberFacts.from_text("سبعون 70 رجلاً")
    target = NumberFacts.from_text("seventy 70 5 men")
    problems = compare_numbers(source, target)
    assert any("5" in p for p in problems)


def test_arabic_and_ascii_digits_compare_equal():
    source = NumberFacts.from_text("٧٠")
    target = NumberFacts.from_text("70")
    assert compare_numbers(source, target) == []


def test_bracket_citation_kept_in_source_shape_has_the_same_numbers():
    from tafsir_flow.arabic import extract_digits, extract_verse_refs

    for arabic, english in [
        ("[الْحِجْرِ: ٨٧]", "[al-Ḥijr: 87]"),
        ("[الأحزاب ٧٠، ٧١]", "[al-Aḥzāb 70, 71]"),
    ]:
        assert extract_digits(arabic) == extract_digits(english)
        assert extract_verse_refs(arabic) == extract_verse_refs(english)
