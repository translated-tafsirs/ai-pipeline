"""Find glossary terms in Arabic text by lemma, with CAMeL Tools.

Plain substring matching is wrong for short terms: ``حد`` occurs inside
``حدثنا`` and ``واحد``, ``علم`` inside ``أعلم`` and ``يعلمون``, ``دين`` inside
``المدينة``. A morphological analyzer knows what each word is made of, so a
term matches a word only when they share a lemma:

* ``علم`` (knowledge) matches العلم، بالعلم، علمه، علما — not أعلم، يعلمون، العلماء
* ``نبي`` matches the broken plural الأنبياء
* ``شرك`` matches الشرك، بالشرك — not المشركين، يشرك

Rules, each fixing a case measured on Ibn Kathir:

1. The term is read as a bare word, without clitics (``وحي`` is وَحْي, not
   وَ + حَيّ). A term written with ال (``الصلاة``) falls back to the word
   without it when the full form has no such reading (``الله`` does;
   ``الجنة`` is جَنّة, not the verb أَلْجَنَه with an attached pronoun).
2. Glossary terms are written in dictionary form, so readings whose lemma
   IS the term win (``ربا`` is رِبا, not رَبّ in the accusative).
3. Noun terms match noun readings only (``حج`` does not match ``يحجون``);
   a term with no noun reading (``استوى``) matches by its verb lemma.
4. The question-particle reading (أَ + word) is ignored: ``أحد`` is "one", not
   "a limit?".
5. A word the database does not know is read as a name (``لفلان`` is
   ل + فلان); a term word with no reading at all matches only itself.
6. Where terms overlap, the longest wins: inside ``مصحف القرآن`` the shorter
   term ``القرآن`` is not counted (it still counts where it stands alone).
7. Vowel marks narrow the readings: most of a classical tafsir is (partly)
   vowelled, and ``الْكِتَابُ`` is كِتاب (book), not كُتّاب (writers);
   ``الْجِنَّةِ`` is the jinn, not Paradise. Only readings whose vowelled form
   agrees with every mark written on the word are kept; marks that fit no
   reading (a typo in the source) are ignored. The same holds for a
   glossary term written with marks.

What remains ambiguous is real homography in UNVOWELLED text — ``سنة`` (year
or sunna), ``علم`` (knowledge or flag) — which only reading the sentence
could resolve. Both readings are kept.

Setup: CAMeL Tools is installed without its dependencies (the analyzer
needs none of torch/transformers), plus its 40 MB database::

    pip install --no-deps "camel-tools==1.6.*"
    camel_data -i morphology-db-msa-r13
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from functools import cache, lru_cache

from tafsir_flow.arabic import normalize_term

DATABASE = "calima-msa-r13"  # GPL v2; the LDC-licensed s31 database is NOT used

_SETUP = (
    'CAMeL Tools is needed to match glossary terms. Install it with:\n'
    '    pip install --no-deps "camel-tools==1.6.*"\n'
    "    camel_data -i morphology-db-msa-r13"
)

# A word: Arabic letters with the vowel marks written on them. Tatweel and
# Quranic annotation signs are dropped first (``_STRIP``).
_LETTER = "ء-يٱ-ۓ"
_MARK = "\u064b-\u0652"  # tanween, fatha, damma, kasra, shadda, sukun
_WORD = re.compile(f"[{_LETTER}][{_LETTER}{_MARK}]*")
_STRIP = re.compile(r"[\u0610-\u061a\u0653-\u065f\u0640\u0670\u06d6-\u06ed]")
_MARKS = re.compile(f"[{_MARK}]")
_VOWELS = frozenset("\u064e\u064f\u0650")  # fatha, damma, kasra
_FOLD = str.maketrans({"ٱ": "ا"})  # alef wasla -> alef (Quranic script)

_NOMINAL = frozenset(
    {"noun", "noun_prop", "noun_quant", "noun_num", "adj", "adj_comp", "adj_num"}
)
_NO_CLITIC = frozenset({"0", "na"})
_PROCLITICS = ("prc0", "prc1", "prc2", "prc3")

Key = tuple[str, bool]  # (lemma, is_nominal); ("=word", False) for unknown words


@cache
def _analyzer():
    try:
        from camel_tools.morphology.analyzer import Analyzer
        from camel_tools.morphology.database import MorphologyDB
    except ImportError as exc:
        raise RuntimeError(_SETUP) from exc
    try:
        db = MorphologyDB.builtin_db(DATABASE)
    except FileNotFoundError as exc:
        raise RuntimeError(_SETUP) from exc
    # unknown words (rare names) still get proper-noun readings, clitics split off
    return Analyzer(db, backoff="NOAN_PROP")


def _dediac(text: str) -> str:
    return normalize_term(text)


def _words(text: str) -> list[str]:
    """The words of ``text``, keeping their vowel marks (rule 7)."""
    return _WORD.findall(_STRIP.sub("", unicodedata.normalize("NFKC", text)).translate(_FOLD))


def _letters_and_marks(word: str) -> list[tuple[str, frozenset[str]]]:
    """``الْكِتَابُ`` -> [(ا, {}), (ل, {sukun}), (ك, {kasra}), ...]."""
    out: list[tuple[str, frozenset[str]]] = []
    for ch in word:
        if _MARKS.fullmatch(ch):
            if out:
                out[-1] = (out[-1][0], out[-1][1] | {ch})
        else:
            out.append((ch, frozenset()))
    return out


def _agrees(written: list[tuple[str, frozenset[str]]], diac: str) -> bool:
    """No letter carries a different short vowel in the reading than written.

    Only fatha, damma and kasra are compared, and only where both sides have
    one: CAMeL leaves out vowels the spelling implies (the fatha before an
    alef) and sukun, and sources leave out most marks. The last letter is
    not compared: its vowel is the case ending. A reading whose letters
    differ in number (hamza spellings...) cannot be compared and is kept.
    """
    reading = _letters_and_marks(_STRIP.sub("", diac).translate(_FOLD))
    if len(reading) != len(written):
        return True
    for (_, marks), (_, r_marks) in zip(written[:-1], reading[:-1], strict=True):
        vowel, r_vowel = marks & _VOWELS, r_marks & _VOWELS
        if vowel and r_vowel and vowel != r_vowel:
            return False
    return True


def _readings(word: str) -> list[dict]:
    """CAMeL's analyses of ``word``, narrowed by its vowel marks (rule 7)."""
    analyses = _analyzer().analyze(_dediac(word))
    written = _letters_and_marks(word)
    if not any(marks for _, marks in written):
        return analyses
    fitting = [a for a in analyses if _agrees(written, a.get("diac", ""))]
    return fitting or analyses


@lru_cache(maxsize=500_000)
def word_keys(word: str) -> frozenset[Key]:
    """Every lemma a word in running text can have (rule 4: no question particle)."""
    keys = {
        (a["lex"], a["pos"] in _NOMINAL)
        for a in _readings(word)
        if a.get("prc0") != "Aa_ques"
    }
    word = _dediac(word)
    bare = word[2:] if word.startswith("ال") and len(word) > 3 else word
    keys.add(("=" + bare, False))  # rule 5: an unknown word still matches itself
    return frozenset(keys)


@lru_cache(maxsize=100_000)
def _term_word_keys(word: str) -> frozenset[Key]:
    """The lemmas a glossary term's word stands for (rules 1-3, 5)."""
    candidates = [word]
    if _dediac(word).startswith("ال") and len(_dediac(word)) > 3:
        candidates.append(_without_article(word))
    found: list[tuple[str, list[dict], bool]] = []
    for form in candidates:
        bare = [
            a for a in _readings(form)
            if all(a.get(k, "0") in _NO_CLITIC for k in _PROCLITICS[1:])
            and a.get("prc0", "0") in _NO_CLITIC | {"Al_det"}  # the article may be written
            and a.get("enc0", "0") in _NO_CLITIC  # dictionary form: no attached pronoun
        ]
        # A term written with ال is read with the article: الباب is باب, not
        # أَلْباب (the plural of لُبّ).
        bare = [a for a in bare if a.get("prc0") == "Al_det"] or bare
        nominal = [a for a in bare if a["pos"] in _NOMINAL]
        if nominal or bare:
            found.append((form, nominal or bare, bool(nominal)))
    # the first form with a dictionary-form reading: الذين stays a relative
    # pronoun (not the noun ذين); الجنة, whose only bare reading is the verb
    # أَلْجَنَه + pronoun, is read as جنة
    if found:
        form, readings, nominal = found[0]
        written = _dediac(form)
        if written.startswith("ال") and len(written) > 3:
            written = written[2:]  # الآخرة is the lemma آخرة, not also آخر
        exact = [a for a in readings if _dediac(a["lex"]) == written]
        return frozenset((a["lex"], nominal) for a in exact or readings)
    return frozenset({("=" + _dediac(candidates[-1]), False)})


def _without_article(word: str) -> str:
    """``الْكِتَابُ`` -> ``كِتَابُ``: drop ال and the marks written on it."""
    letters = 0
    for i, ch in enumerate(word):
        if not _MARKS.fullmatch(ch):
            letters += 1
            if letters == 3:
                return word[i:]
    return word


def term_keys(term: str) -> tuple[frozenset[Key], ...]:
    """One key set per word of the term."""
    return tuple(_term_word_keys(w) for w in _words(term))


def is_noun_phrase(term: str) -> bool:
    """The term's first word can be a noun or adjective (or is unknown, i.e.
    a rare name). False for verbs (آمنوا), relative pronouns (الذين,
    الذين كفروا) and particles, which are never glossary terms. Only the
    first word is checked: names have verb-shaped parts (أبو أمية بن يعلى,
    يزيد بن هارون)."""
    keys = term_keys(term)
    return bool(keys) and any(nominal or lemma.startswith("=") for lemma, nominal in keys[0])


class TermIndex:
    """Finds which of a set of terms occur in a text.

    Built once per glossary; terms are indexed by the keys of their first
    word, so a lookup costs one step per word of the text, not per term.
    """

    def __init__(self, terms: dict[str, str]) -> None:
        """``terms``: id -> Arabic term."""
        self._starts: dict[Key, list[tuple[str, tuple[frozenset[Key], ...]]]] = defaultdict(list)
        for term_id, arabic in terms.items():
            keys = term_keys(arabic)
            if not keys:
                continue
            for key in keys[0]:
                self._starts[key].append((term_id, keys))

    def find(self, text: str) -> set[str]:
        """The ids of the terms that occur in ``text`` (longest match wins)."""
        return {term_id for term_id, _, _ in self._longest(text)[1]}

    def _longest(self, text: str) -> tuple[list[str], list[tuple[str, int, int]]]:
        """The words of ``text``, and the term occurrences (id, start,
        length) that are not inside a longer one, in text order."""
        words = _words(text)
        matches = self._matches([word_keys(w) for w in words])
        kept: list[tuple[str, int, int]] = []
        taken = [False] * len(words)
        # Longest first; ties by position, then id, so the result never
        # depends on set order (it is part of a prompt, hence a cache key).
        order = sorted(matches.items(), key=lambda m: (-m[1], m[0][1], m[0][0]))
        for (term_id, start), length in order:
            span = range(start, start + length)
            if any(taken[i] for i in span):
                continue  # rule 6: inside a longer term
            for i in span:
                taken[i] = True
            kept.append((term_id, start, length))
        return words, sorted(kept, key=lambda m: (m[1], m[0]))

    def snippets(self, text: str, window: int = 8) -> dict[str, list[str]]:
        """term id -> the places the term occurs in ``text`` (not inside a
        longer term), as the term with up to ``window`` words on either
        side; occurrences whose windows overlap share one place. In text
        order; punctuation is not kept."""
        words, occurrences = self._longest(text)
        spans: dict[str, list[list[int]]] = defaultdict(list)
        for term_id, start, length in occurrences:
            lo, hi = max(0, start - window), min(len(words), start + length + window)
            term_spans = spans[term_id]
            if term_spans and lo < term_spans[-1][1]:
                term_spans[-1][1] = max(term_spans[-1][1], hi)
            else:
                term_spans.append([lo, hi])
        return {t: [" ".join(words[lo:hi]) for lo, hi in s] for t, s in spans.items()}

    def counts(self, text: str) -> Counter[str]:
        """term id -> how often the term occurs in ``text``, not inside a longer term."""
        return Counter(term_id for term_id, _, _ in self._longest(text)[1])

    def find_all(self, text: str) -> set[str]:
        """The ids of the terms that occur in ``text``, inside a longer term too."""
        return {term_id for term_id, _ in self._matches([word_keys(w) for w in _words(text)])}

    def _matches(self, text_keys: list[frozenset[Key]]) -> dict[tuple[str, int], int]:
        """(term id, start word) -> length in words, for every occurrence."""
        matches: dict[tuple[str, int], int] = {}  # (term id, start) -> length
        for start, keys in enumerate(text_keys):
            for key in keys:
                for term_id, words in self._starts.get(key, ()):
                    end = start + len(words)
                    if (term_id, start) in matches or end > len(text_keys):
                        continue
                    if all(text_keys[start + i] & words[i] for i in range(1, len(words))):
                        matches[(term_id, start)] = len(words)
        return matches
