from tafsir_flow.arabic import (
    compare_number_profiles,
    contains_term,
    extract_number_profile,
    normalize_for_match,
    strip_tashkeel,
    to_ascii_digits,
)


def test_to_ascii_digits_arabic_indic_and_persian():
    assert to_ascii_digits("٢٥٥") == "255"
    assert to_ascii_digits("١١٤") == "114"
    assert to_ascii_digits("۱۲۳") == "123"
    assert to_ascii_digits("mixed ٤ and 5") == "mixed 4 and 5"


def test_strip_tashkeel_keeps_letters_drops_marks():
    stripped = strip_tashkeel("ٱلرَّحْمَٰنِ ٱلرَّحِيمِ")
    assert "ح" in stripped and "م" in stripped
    assert not any(0x064B <= ord(ch) <= 0x065F for ch in stripped)
    assert strip_tashkeel(" Salaam  ") == " Salaam  "  # latin untouched


def test_normalize_for_match_unifies_forms():
    assert normalize_for_match("العَالَمِين") == normalize_for_match("العالمين")
    assert normalize_for_match("أَحْمَد") == normalize_for_match("احمد")
    assert normalize_for_match("Tawḥīd!") == "tawḥīd"


def test_extract_number_profile_refs_are_atomic():
    profile = extract_number_profile("انظر سورة البقرة ٢:٢٥٥ والآية ١٤.")
    assert profile.refs == {"2:255": 1}
    assert profile.numbers == {"14": 1}  # '255' not double-counted


def test_extract_number_profile_ascii_equivalent():
    arabic = extract_number_profile("في عام ١٩٩٠ وقع الحدث ٢:٢٠.")
    latin = extract_number_profile("In 1990 the event 2:20 happened.")
    assert arabic.refs == latin.refs == {"2:20": 1}
    assert arabic.numbers == latin.numbers == {"1990": 1}


def test_compare_number_profiles_diff_directions():
    source = extract_number_profile("استبدل ٢:٢٥٥ في عام ١٩٩٠.")
    # translation kept the reference, dropped '1990' and invented '1991'
    target = extract_number_profile("Replaced 2:255 in 1991.")
    diff = compare_number_profiles(source, target)
    assert not diff.clean
    assert diff.missing_numbers == ["1990"]
    assert diff.added_numbers == ["1991"]
    assert diff.missing_refs == [] and diff.added_refs == []

    same = compare_number_profiles(source, source)
    assert same.clean


def test_contains_term_ignores_diacritics_and_case():
    assert contains_term("The Divine Oneness (Tawhid) is central.", "التوحيد") is False
    assert contains_term("The Divine Oneness (Tawhid) is central.", "TAWHID")
    assert contains_term("عن التوحيد والرِّسَالَة", "الرسالة")


def test_multiset_counts():
    source = extract_number_profile("١ ٢ ٣ ٣")
    target = extract_number_profile("1 2 3")
    diff = compare_number_profiles(source, target)
    assert diff.missing_numbers == ["3"]
