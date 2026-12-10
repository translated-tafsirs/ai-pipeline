"""Arabic text utilities: digit normalization, tashkeel stripping, number and
verse-reference extraction, and source/target number comparison.

The NumberExtractor nodes are pure functions on these helpers — no ML involved:
verse references ("2:255" / "٢:٢٥٥") are extracted first as atomic tokens, then
plain digit runs, and the two multisets are compared between source and
translation.

Known v1 limitation: numbers written as words ("سبع آيات", "seventy") are not
compared; see README roadmap.
"""

from __future__ import annotations

import re
from collections import Counter as CounterType
from dataclasses import dataclass, field

# Arabic-Indic (U+0660-0669) and Persian/Eastern (U+06F0-06F9) digits -> ASCII
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PERSIAN = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
DIGIT_TABLE = {**_ARABIC_INDIC, **_PERSIAN}

# Tashkeel (harakat, tanwin, shadda, sukun, small marks) + Quranic annotation
# signs + tatweel. Used only for matching, never for display text.
_TASHKEEL_CHARS = (
    "\u0610\u0611\u0612\u0613\u0614\u0615\u0616\u0617\u0618\u0619\u061a"
    "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655\u0656"
    "\u0657\u0658\u0659\u065a\u065b\u065c\u065d\u065e\u065f"
    "\u0670"
    "\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06dc\u06dd\u06de\u06df"
    "\u06e0\u06e1\u06e2\u06e3\u06e4\u06e5\u06e6\u06e7\u06e8\u06e9"
    "\u06ea\u06eb\u06ec\u06ed"
)
TASHKEEL_TABLE = str.maketrans("", "", _TASHKEEL_CHARS + "\u0640")

_TASHKEEL_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")

# "2:255" / "٢:٢٥٥" / "2 : 255" — atomic verse references
VERSE_REF_RE = re.compile(r"(?<![\d.:])(\d{1,3})\s*[:：]\s*(\d{1,3})(?![\d:])")
# plain digit runs (after references have been removed)
DIGIT_RUN_RE = re.compile(r"\d+")


def to_ascii_digits(text: str) -> str:
    """Normalize Arabic-Indic/Persian digits to ASCII ('٢٥٥' -> '255')."""
    return text.translate(DIGIT_TABLE)


def strip_tashkeel(text: str) -> str:
    """Remove harakat/tanwin/shadda/sukun, Quranic annotation marks, tatweel."""
    return _TASHKEEL_RE.sub("", text)


def normalize_for_match(text: str) -> str:
    """Aggressive normalization for term matching only (not for display):
    strip tashkeel, unify alef/alef-maksura/ya forms, drop punctuation,
    lowercase, collapse whitespace."""
    text = strip_tashkeel(text)
    text = text.translate(
        str.maketrans(
            {
                "\u0623": "\u0627",  # أ -> ا
                "\u0625": "\u0627",  # إ -> ا
                "\u0622": "\u0627",  # آ -> ا
                "\u0649": "\u064a",  # ى -> ي
                "\u0629": "\u0647",  # ة -> ه
            }
        )
    )
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class NumberProfile:
    """All numeric content of one text: verse references + bare digit runs.

    Both Counters hold normalized tokens ('2:255', '255'), so source (Arabic-
    Indic) and target (ASCII) are directly comparable.
    """

    refs: CounterType[str] = field(default_factory=CounterType)
    numbers: CounterType[str] = field(default_factory=CounterType)

    @property
    def total(self) -> int:
        return sum(self.refs.values()) + sum(self.numbers.values())


def extract_number_profile(text: str) -> NumberProfile:
    """Extract verse references (as atomic tokens) and remaining digit runs."""
    normalized = to_ascii_digits(text)
    profile = NumberProfile()

    def _keep(match: re.Match) -> str:
        surah, ayah = match.group(1), match.group(2)
        profile.refs[f"{int(surah)}:{int(ayah)}"] += 1
        return " "  # blank it out so its digits don't count twice

    remaining = VERSE_REF_RE.sub(_keep, normalized)
    for run in DIGIT_RUN_RE.findall(remaining):
        # '114' vs '114.0' vs padded '07': compare by integer value
        profile.numbers[str(int(run))] += 1
    return profile


@dataclass
class NumberDiff:
    missing_refs: list[str] = field(default_factory=list)   # in source, not target
    added_refs: list[str] = field(default_factory=list)     # in target, not source
    missing_numbers: list[str] = field(default_factory=list)
    added_numbers: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (
            self.missing_refs or self.added_refs or self.missing_numbers or self.added_numbers
        )

    def describe(self) -> list[str]:
        out = []
        if self.missing_refs:
            out.append(f"missing verse reference(s): {', '.join(self.missing_refs)}")
        if self.added_refs:
            out.append(f"verse reference(s) not in source: {', '.join(self.added_refs)}")
        if self.missing_numbers:
            out.append(f"missing number(s): {', '.join(self.missing_numbers)}")
        if self.added_numbers:
            out.append(f"number(s) not in source: {', '.join(self.added_numbers)}")
        return out


def compare_number_profiles(source: NumberProfile, target: NumberProfile) -> NumberDiff:
    """Multiset difference: every source number/reference must survive."""
    diff = NumberDiff()
    for ref, count in (source.refs - target.refs).items():
        diff.missing_refs.extend([ref] * count)
    for ref, count in (target.refs - source.refs).items():
        diff.added_refs.extend([ref] * count)
    for num, count in (source.numbers - target.numbers).items():
        diff.missing_numbers.extend([num] * count)
    for num, count in (target.numbers - source.numbers).items():
        diff.added_numbers.extend([num] * count)
    return diff


def contains_term(translation: str, term: str) -> bool:
    """Loose containment check used by the target-side term coverage check."""
    norm_translation = normalize_for_match(translation)
    return normalize_for_match(term) in norm_translation
