# cleaning and standardisation of arabic text, removal of diacritics, unification of spellin variants, arabic letter counts etc

from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u06D6-\u06ED]")
_ARABIC_LETTER = re.compile(r"[\u0621-\u064A]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for comparison.

    Removes diacritics, unifies common alef/ya/ta marbuta variants, and
    collapses whitespace.
    """
    text = unicodedata.normalize("NFKC", text or "")
    text = _DIACRITICS.sub("", text)

    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def arabic_tokens(text: str) -> list[str]:
    normalized = normalize_arabic(text)
    return normalized.split(" ") if normalized else []


def arabic_letter_count(text: str) -> int:
    return len(_ARABIC_LETTER.findall(text or ""))


def to_western_digits(text: str) -> str:
    return (text or "").translate(_AR_DIGITS)


def normalize_english(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def english_tokens(text: str) -> list[str]:
    return normalize_english(text).split()