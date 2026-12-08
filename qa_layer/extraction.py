# extraction of important items such as numbers, dates, references, likely names, negations, conditions

from __future__ import annotations

import re
from dataclasses import dataclass

from .arabic import normalize_arabic, to_western_digits


_NUM_RE = re.compile(r"[0-9٠-٩]+(?:[.,٫][0-9٠-٩]+)?")

_AR_NUMBER_WORDS = {
    "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2,
    "ثلاثه": 3, "ثلاث": 3, "اربعه": 4, "اربع": 4,
    "خمسه": 5, "خمس": 5, "سته": 6, "ست": 6,
    "سبعه": 7, "سبع": 7, "ثمانيه": 8, "ثماني": 8,
    "تسعه": 9, "تسع": 9, "عشره": 10, "عشر": 10,
    "عشرون": 20, "عشرين": 20, "ثلاثون": 30, "ثلاثين": 30,
    "اربعون": 40, "اربعين": 40, "خمسون": 50, "خمسين": 50,
    "ستون": 60, "ستين": 60, "سبعون": 70, "سبعين": 70,
    "ثمانون": 80, "ثمانين": 80, "تسعون": 90, "تسعين": 90,
    "مائه": 100, "مئه": 100, "مايه": 100, "ميه": 100,
    "الف": 1000, "الاف": 1000,
}

_EN_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "both": 2, "twice": 2,
}

_AR_NEGATION = ["لا", "لم", "لن", "ليس", "ليست", "ما"]
_EN_NEGATION = ["not", "no", "never", "none", "cannot", "without"]

_AR_CONDITION = ["اذا", "إن", "ان", "كلما"]
_EN_CONDITION = ["if", "when", "whenever", "provided", "unless"]

_AR_MODALITY = ["يجب", "ينبغي", "لا يجوز", "قد", "ربما", "يجوز"]
_EN_MODALITY = [
    "must", "should", "may", "might", "can", "cannot",
    "perhaps", "possibly", "permissible", "forbidden",
]

_REFERENCE_RE = re.compile(r"\b(\d{1,3}):(\d{1,3})(?:-(\d{1,3}))?\b")

# Arabic tokens that should never be treated as personal names.
_AR_NON_NAME_TOKENS = {
    "الله", "الرحمن", "الرحيم", "تعالى", "سبحانه", "جل",
    "قال", "يقول", "بسم", "شيء", "كل", "ابتداء", "باسم",
    "في", "من", "الى", "على", "ان", "إن", "ما", "هو", "هي",
}

# Arabic patterns that strongly indicate a person's name.
_AR_PERSON_NAME_RE = re.compile(
    r"(?:ابن|بن|أبو|ام|عبيد|عبد)\s+[\u0600-\u06FF]+"
    r"|(?:عن|حدثنا|أخبرنا|روى|قال)\s+[\u0600-\u06FF]{3,}"
)

_EN_PERSON_NAME_RE = re.compile(
    r"\b(?:Ibn|Bin|Abu|Abd|Abdullah|Muhammad|Ahmad|Ali|Umar|Uthman|Bukhari|Muslim|Tirmidhi|Tabari|Kathir|Saadi|Baghawi)\b"
    r"|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
)


@dataclass
class Extraction:
    digits: list[str]
    number_values: list[int]
    names: list[str]
    references: list[str]
    negations: list[str]
    conditions: list[str]
    modality: list[str]


def extract_digits(text: str) -> list[str]:
    values: list[str] = []

    for match in _NUM_RE.findall(text or ""):
        value = to_western_digits(match)
        value = value.replace("٫", ".").replace(",", "")
        value = value.lstrip("0") or "0"
        values.append(value)

    return values


def extract_arabic_number_values(text: str) -> list[int]:
    normalized = normalize_arabic(text)
    values: list[int] = []

    for token in normalized.split():
        base = token

        for prefix in ("وال", "بال", "فال", "ال", "و", "ف", "ب", "ل"):
            if base.startswith(prefix) and base[len(prefix):] in _AR_NUMBER_WORDS:
                base = base[len(prefix):]
                break

        if base in _AR_NUMBER_WORDS:
            values.append(_AR_NUMBER_WORDS[base])

    return values


def extract_english_number_values(text: str) -> list[int]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return [
        _EN_NUMBER_WORDS[word]
        for word in words
        if word in _EN_NUMBER_WORDS
    ]


def extract_arabic_names(text: str) -> list[str]:
    """Extract only plausible Arabic personal names.

    This is deliberately conservative. Generic Arabic words must not be
    treated as names, otherwise every religious term creates a false positive.
    """
    normalized = normalize_arabic(text)
    candidates: list[str] = []

    for match in _AR_PERSON_NAME_RE.finditer(normalized):
        candidate = match.group(0).strip()

        # Remove the leading attribution verb, retaining the likely name.
        candidate = re.sub(
            r"^(?:عن|حدثنا|أخبرنا|روى|قال)\s+",
            "",
            candidate,
        )

        tokens = candidate.split()

        if tokens and tokens[-1] not in _AR_NON_NAME_TOKENS:
            candidates.append(tokens[-1])

    return list(dict.fromkeys(candidates))


def extract_english_names(text: str) -> list[str]:
    candidates = _EN_PERSON_NAME_RE.findall(text or "")
    return list(dict.fromkeys(candidates))


def extract_references(text: str) -> list[str]:
    return [
        match.group(0)
        for match in _REFERENCE_RE.finditer(text or "")
    ]


def extract_linguistic_signals(
    text: str,
    language: str,
) -> tuple[list[str], list[str], list[str]]:
    normalized = (
        normalize_arabic(text)
        if language == "ar"
        else (text or "").lower()
    )

    tokens = normalized.split()

    negations: list[str] = []
    conditions: list[str] = []
    modality: list[str] = []

    signal_groups = (
        (_AR_NEGATION, _EN_NEGATION, negations),
        (_AR_CONDITION, _EN_CONDITION, conditions),
        (_AR_MODALITY, _EN_MODALITY, modality),
    )

    for arabic_markers, english_markers, output in signal_groups:
        markers = arabic_markers if language == "ar" else english_markers

        for marker in markers:
            if marker in tokens or (language == "ar" and marker in normalized):
                output.append(marker)

    return (
        list(dict.fromkeys(negations)),
        list(dict.fromkeys(conditions)),
        list(dict.fromkeys(modality)),
    )


def extract(text: str, language: str) -> Extraction:
    digits = extract_digits(text)

    number_values = (
        extract_arabic_number_values(text)
        if language == "ar"
        else extract_english_number_values(text)
    )

    names = (
        extract_arabic_names(text)
        if language == "ar"
        else extract_english_names(text)
    )

    negations, conditions, modality = extract_linguistic_signals(
        text,
        language,
    )

    return Extraction(
        digits=digits,
        number_values=number_values,
        names=names,
        references=extract_references(text),
        negations=negations,
        conditions=conditions,
        modality=modality,
    )