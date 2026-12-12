"""The persistent glossary: one JSON file per target language.

Every run READS the file first, the glossary step ADDS the new terms it
finds, and the file is saved before translation starts. It lives in
``<output>/glossary/<language>.json`` by default (``glossary.path`` in
pipeline.yaml), so one glossary can be shared by every tafsir translated
into that language — Ibn Kathir and al-Tabari use the same terminology.

Rules
    * Add-only: an existing entry is never changed by the pipeline. Fix a
      translation by editing the file; the pipeline keeps your version.
    * To drop a term, set ``"ignore": true`` on it. Deleting the entry
      would let the next run add it back.
    * Entries are keyed by the NORMALIZED Arabic (no diacritics, NFKC,
      lowercase), so ``مُحَمَّد`` and ``محمد`` are one entry. A new term
      with the same lemmas as an existing one (الإيمان when إيمان is
      there) is the same term and is not added again.
    * A term can have several senses (باب: "chapter" in a heading,
      "category" in من باب), each with a note saying when it applies. A
      prompt shows them all and the translator picks; the terminology check
      accepts any of them. Senses are decided once for the whole book
      (``nodes/glossary.py``) or written by hand.

The file is pretty-printed and sorted so it diffs cleanly and is easy to
edit. A file that cannot be read is an error, never silently replaced —
it is your data.

File shape::

    {
      "version": 2,
      "language": "en",
      "entries": {
        "باب": {
          "arabic": "باب",
          "senses": [
            {"translation": "chapter", "when": "a heading or division of a book"},
            {"translation": "category", "when": "من باب: of the kind or sense of"}
          ],
          "note": "",
          "ignore": false,
          "sources": ["tafsir-ibn-abi-zamanin"]
        }
      }
    }

A version 1 file (one ``"translation"`` per entry) still loads: each entry
becomes one sense, and it is saved as version 2.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field, PrivateAttr, ValidationError, model_validator

from tafsir_flow.arabic import normalize_term
from tafsir_flow.schemas import Sense, TermPair
from tafsir_flow.term_match import TermIndex, term_keys

FORMAT_VERSION = 2


class GlossaryError(RuntimeError):
    """The glossary file exists but cannot be used (it is never overwritten)."""


class GlossaryEntry(BaseModel):
    arabic: str
    senses: list[Sense] = Field(default_factory=list)
    note: str = ""
    ignore: bool = False
    sources: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _one_translation(cls, data):
        """Version 1 entries have one ``translation``: it is the one sense."""
        if isinstance(data, dict) and "translation" in data:
            data = dict(data)
            translation = data.pop("translation")
            if not data.get("senses") and translation:
                data["senses"] = [{"translation": translation}]
        return data

    @property
    def translations(self) -> list[str]:
        return [s.translation for s in self.senses if s.translation.strip()]

    def display(self) -> str:
        """How a prompt shows the entry: the translation, or each sense
        with when it applies."""
        if len(self.senses) == 1:
            return self.senses[0].translation
        return " | ".join(
            f"{s.translation} ({s.when})" if s.when else s.translation for s in self.senses
        )


def same_term(a: tuple, b: tuple) -> bool:
    """Whether two terms' ``term_keys`` name the same term.

    Vowel marks narrow a word's readings, so the same term written with
    and without them (or in another case: المؤمنون, المؤمنين) can have
    more readings in one spelling than in the other: it is the same term
    when, word by word, one spelling's readings include the other's.
    """
    return len(a) == len(b) and all(x <= y or y <= x for x, y in zip(a, b, strict=True))


class GlossaryFile(BaseModel):
    version: int = FORMAT_VERSION
    language: str
    entries: dict[str, GlossaryEntry] = Field(default_factory=dict)
    _index: TermIndex | None = PrivateAttr(default=None)
    _by_lemmas: list | None = PrivateAttr(default=None)

    # ------------------------------------------------------------ files

    @classmethod
    def load(cls, path: Path, language: str) -> GlossaryFile:
        """The glossary at ``path``, or an empty one if the file is absent."""
        if not path.exists():
            return cls(language=language)
        try:
            glossary = cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise GlossaryError(
                f"Cannot read the glossary {path}: {exc}. Fix or move the file; "
                f"it is never overwritten automatically."
            ) from exc
        glossary.version = FORMAT_VERSION
        if glossary.language != language:
            raise GlossaryError(
                f"{path} is the '{glossary.language}' glossary, but this run translates "
                f"into '{language}'. Point glossary.path at the right file."
            )
        return glossary

    def save(self, path: Path) -> None:
        """Write atomically (tmp file + replace), pretty-printed and sorted."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump()
        data["entries"] = dict(sorted(data["entries"].items()))
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    # ------------------------------------------------------------ use

    def add(self, pairs: list[TermPair], source: str) -> int:
        """Add one-sense terms (``add_term``). Returns the number added."""
        return sum(
            self.add_term(p.arabic, [Sense(translation=p.translation)], source, p.note)
            for p in pairs
        )

    def add_term(
        self, arabic: str, senses: list[Sense], source: str, note: str = "",
        ignore: bool = False,
    ) -> bool:
        """Add a new term; an existing one (same normalized Arabic, or the
        same lemmas) only gains ``source``. Returns whether it was added.
        With ``ignore`` the term is kept without senses: it is known (no
        later run asks about it again) but never shown to a prompt."""
        arabic = arabic.strip()
        senses = [
            Sense(translation=s.translation.strip(), when=s.when.strip())
            for s in senses if s.translation.strip()
        ]
        key = normalize_term(arabic)
        if not key or not (senses or ignore):
            return False
        entry = self.find(arabic)
        if entry is not None:
            if source not in entry.sources:
                entry.sources.append(source)
            return False
        if len(senses) == 1:
            senses[0].when = ""
        self.entries[key] = GlossaryEntry(
            arabic=arabic, senses=[] if ignore else senses, note=note.strip(),
            ignore=ignore, sources=[source],
        )
        if self._by_lemmas is not None:
            self._by_lemmas.append((term_keys(arabic), self.entries[key]))
        self._index = None
        return True

    def find(self, arabic: str) -> GlossaryEntry | None:
        """The entry for ``arabic``: the same normalized spelling, or the
        same term in another spelling (``same_term``)."""
        entry = self.entries.get(normalize_term(arabic))
        if entry is not None:
            return entry
        if self._by_lemmas is None:
            self._by_lemmas = [(term_keys(e.arabic), e) for e in self.entries.values()]
        keys = term_keys(arabic)
        return next((e for other, e in self._by_lemmas if same_term(keys, other)), None)

    def relevant(self, text: str) -> dict[str, str]:
        """arabic -> how a prompt shows it (``GlossaryEntry.display``), for
        the usable entries that occur in ``text``.

        This is what a prompt sees: only the terms of its own chunk, so the
        prompts stay small however large the glossary grows, and a chunk's
        cache key changes only when ITS terms change. Terms are found by
        lemma, not substring (``term_match.py``): ``حد`` is not found in
        ``حدثنا``, and inside a longer term the shorter one does not count.
        """
        return {entry.arabic: entry.display() for entry in self.occurring(text)}

    def occurring(self, text: str) -> list[GlossaryEntry]:
        """The usable entries that occur in ``text``, in key order."""
        if self._index is None:
            self._index = TermIndex(
                {k: e.arabic for k, e in self.entries.items() if not e.ignore and e.translations}
            )
        found = self._index.find(text)
        return [entry for key, entry in sorted(self.entries.items()) if key in found]

    def __len__(self) -> int:
        return sum(1 for e in self.entries.values() if not e.ignore)
