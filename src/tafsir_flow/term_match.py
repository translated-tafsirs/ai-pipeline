"""Find glossary terms in Arabic text by lemma, with CAMeL Tools.

Plain substring matching is wrong for short terms: ``حد`` occurs inside
``حدثنا`` and ``واحد``, ``علم`` inside ``أعلم`` and ``يعلمون``, ``دين`` inside
``المدينة``. A morphological analyzer knows what each word is made of, so a
term matches a word only when they share a lemma:

* ``علم`` (knowledge) matches العلم، بالعلم، علمه، علما — not أعلم، يعلمون، العلماء
* ``نبي`` matches the broken plural الأنبياء
* ``شرك`` matches الشرك، بالشرك — not المشركين، يشرك

Rules, each fixing a case measured on Ibn Kathir:

1. The term is read as a bare word, without proclitics (``وحي`` is وَحْي, not
   وَ + حَيّ). A term written with ال (``الصلاة``) falls back to the word
   without it when the full form has no bare reading (``الله`` does).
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

What remains ambiguous is real homography in unvowelled text — ``سنة`` (year
or sunna), ``علم`` (knowledge or flag) — which only reading the sentence
could resolve. Both readings are kept.

Setup: CAMeL Tools is installed without its dependencies (the analyzer
needs none of torch/transformers), plus its 40 MB database::

    pip install --no-deps "camel-tools==1.6.*"
    camel_data -i morphology-db-msa-r13
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import cache, lru_cache

from tafsir_flow.arabic import normalize_term

DATABASE = "calima-msa-r13"  # GPL v2; the LDC-licensed s31 database is NOT used

_SETUP = (
    'CAMeL Tools is needed to match glossary terms. Install it with:\n'
    '    pip install --no-deps "camel-tools==1.6.*"\n'
    "    camel_data -i morphology-db-msa-r13"
)

# Arabic letters (diacritics are already removed by normalize_term).
_WORD = re.compile(r"[ء-يٱ-ۓ]+")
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
    return _WORD.findall(normalize_term(text).translate(_FOLD))


@lru_cache(maxsize=500_000)
def word_keys(word: str) -> frozenset[Key]:
    """Every lemma a word in running text can have (rule 4: no question particle)."""
    keys = {
        (a["lex"], a["pos"] in _NOMINAL)
        for a in _analyzer().analyze(word)
        if a.get("prc0") != "Aa_ques"
    }
    bare = word[2:] if word.startswith("ال") and len(word) > 3 else word
    keys.add(("=" + bare, False))  # rule 5: an unknown word still matches itself
    return frozenset(keys)


@lru_cache(maxsize=100_000)
def _term_word_keys(word: str) -> frozenset[Key]:
    """The lemmas a glossary term's word stands for (rules 1-3, 5)."""
    candidates = [word]
    if word.startswith("ال") and len(word) > 3:
        candidates.append(word[2:])
    for form in candidates:
        bare = [
            a for a in _analyzer().analyze(form)
            if all(a.get(k, "0") in _NO_CLITIC for k in _PROCLITICS)
        ]
        nominal = [a for a in bare if a["pos"] in _NOMINAL]
        readings = nominal or bare
        if not readings:
            continue
        exact = [a for a in readings if _dediac(a["lex"]) == form]
        return frozenset((a["lex"], bool(nominal)) for a in exact or readings)
    return frozenset({("=" + candidates[-1], False)})


def term_keys(term: str) -> tuple[frozenset[Key], ...]:
    """One key set per word of the term."""
    return tuple(_term_word_keys(w) for w in _words(term))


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
        text_keys = [word_keys(w) for w in _words(text)]
        matches = self._matches(text_keys)
        found: set[str] = set()
        taken = [False] * len(text_keys)
        for (term_id, start), length in sorted(matches.items(), key=lambda m: -m[1]):
            span = range(start, start + length)
            if any(taken[i] for i in span):
                continue  # rule 6: inside a longer term
            for i in span:
                taken[i] = True
            found.add(term_id)
        return found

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
