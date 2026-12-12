"""Arabic text primitives: digits, verse references, term matching.

Everything here is a pure function with no I/O and no LLM — deliberately
so that number checking and terminology checking are deterministic and
testable. Comparison always happens on *normalized* text:

* digits: Arabic-Indic (٠-٩) and Persian (۰-۹) are folded to ASCII 0-9,
  so "٧٠" in the source matches "70" in the translation.
* terms: NFKC folding + diacritics/tatweel removal + lowercase, so
  "مُحَمَّد" matches "محمد".
"""

from __future__ import annotations

import re
import unicodedata

# Arabic-Indic (U+0660-0669) and Eastern Arabic-Indic/Persian (U+06F0-06F9).
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩" "۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Quranic diacritics and marks that must never block a term match:
# U+0610-061A (Quranic annotation), U+064B-065F (harakat/tanween/shadda),
# U+0640 (tatweel), U+0670 (superscript alef).
_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0640\u0670]")

# A verse reference like "2:255" as ONE atomic token. The look-arounds
# prevent matching inside longer digit runs or chained refs (e.g. "12:34:56"
# or "16:30:00"), and — importantly — run BEFORE digit extraction so a ref
# is never double-counted as two bare numbers.
_VERSE_REF = re.compile(r"(?<![\d:])(\d{1,3}):(\d{1,3})(?![\d:])")

_DIGIT_RUN = re.compile(r"\d+")


def normalize_digits(text: str) -> str:
    """Fold Arabic-Indic/Persian digits to ASCII ("٧٠" -> "70")."""
    return text.translate(_ARABIC_DIGITS)


def extract_verse_refs(text: str) -> list[str]:
    """All verse references, normalized to "surah:ayah" strings.

    Order-insensitive consumers should compare these as multisets.
    """
    text = normalize_digits(text)
    return [f"{m.group(1)}:{m.group(2)}" for m in _VERSE_REF.finditer(text)]


def extract_digits(text: str) -> list[int]:
    """Every bare number as an int, with verse references removed first.

    Values (not strings) are returned so "٧" and "7" compare equal.
    """
    text = normalize_digits(text)
    text = _VERSE_REF.sub(" ", text)  # refs are atomic; don't re-count their digits
    return [int(run) for run in _DIGIT_RUN.findall(text)]


def normalize_term(term: str) -> str:
    """Fold a term for matching: NFKC, no diacritics, lowercase, no tatweel."""
    text = unicodedata.normalize("NFKC", term)
    text = _DIACRITICS.sub("", text)
    return " ".join(text.lower().split())


# "the prophets" in the glossary also accepts "prophets" and "Allah's prophets".
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an) ")


def contains_term(haystack: str, term: str) -> bool:
    """True if the normalized ``term`` occurs anywhere in normalized ``haystack``.

    Used on the TRANSLATION side (is the glossary rendering in the text?).
    Containment on purpose: it accepts plurals ("prophets" for "prophet")
    and works for languages without spaces. Arabic terms are found by
    lemma instead (``term_match.py``), because substrings of short Arabic
    terms are everywhere (``حد`` in ``حدثنا``).
    """
    needle = _fold_latin(normalize_term(term))
    needle = _LEADING_ARTICLE.sub("", needle) or needle
    text = _fold_latin(normalize_term(haystack))
    if needle in text:
        return True
    # A suffix can change the last letter: Turkish karşılık -> karşılığı,
    # kitap -> kitabı; English prophecy -> prophecies.
    return len(needle) >= 5 and re.search(re.escape(needle[:-1]) + r"\w\w", text) is not None


# Transliteration marks: "tafsīr" also accepts "tafsir", "fatḥa" "fatha",
# "ʿAbd Allāh" "Abd Allah". Only Latin letters are folded; Arabic and other
# scripts are left as normalize_term made them.
_TRANSLIT_SIGNS = re.compile(r"[ʿʾ‘’'`]")


def _fold_latin(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", _TRANSLIT_SIGNS.sub("", text))
    return unicodedata.normalize("NFC", "".join(
        ch for i, ch in enumerate(decomposed)
        if not (unicodedata.combining(ch) and i and decomposed[i - 1].isascii())
    ))
