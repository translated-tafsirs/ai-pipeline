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
    * When two glossary batches propose the same new term, the earlier
      batch (in text order) wins, so the result does not depend on which
      LLM call finished first.

The file is pretty-printed and sorted so it diffs cleanly and is easy to
edit. A file that cannot be read is an error, never silently replaced —
it is your data.

File shape::

    {
      "version": 1,
      "language": "en",
      "entries": {
        "مالك يوم الدين": {
          "arabic": "مالك يوم الدين",
          "translation": "Master of the Day of Judgment",
          "note": "",
          "ignore": false,
          "sources": ["tafsir-ibn-kathir"]
        }
      }
    }
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field, PrivateAttr, ValidationError

from tafsir_flow.arabic import normalize_term
from tafsir_flow.schemas import TermPair
from tafsir_flow.term_match import TermIndex, term_keys

FORMAT_VERSION = 1


class GlossaryError(RuntimeError):
    """The glossary file exists but cannot be used (it is never overwritten)."""


class GlossaryEntry(BaseModel):
    arabic: str
    translation: str
    note: str = ""
    ignore: bool = False
    sources: list[str] = Field(default_factory=list)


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
        """Add the new terms; existing ones only gain ``source``. Returns
        the number of entries added."""
        added = 0
        for pair in pairs:
            arabic, translation = pair.arabic.strip(), pair.translation.strip()
            key = normalize_term(arabic)
            if not key or not translation:
                continue
            entry = self.entries.get(key) or self._same_lemmas(arabic)
            if entry is None:
                self.entries[key] = GlossaryEntry(
                    arabic=arabic, translation=translation,
                    note=pair.note.strip(), sources=[source],
                )
                added += 1
                if self._by_lemmas is not None:
                    self._by_lemmas.append((term_keys(arabic), self.entries[key]))
            elif source not in entry.sources:
                entry.sources.append(source)
        if added:
            self._index = None
        return added

    def _same_lemmas(self, arabic: str) -> GlossaryEntry | None:
        """The entry whose words have the same lemmas as ``arabic``, if any.

        Vowel marks narrow a word's readings, so the same term written with
        and without them (or in another case: المؤمنون, المؤمنين) can have
        more readings in one spelling than in the other: it is the same term
        when, word by word, one spelling's readings include the other's.
        """
        if self._by_lemmas is None:
            self._by_lemmas = [(term_keys(e.arabic), e) for e in self.entries.values()]
        keys = term_keys(arabic)
        for other, entry in self._by_lemmas:
            if len(other) == len(keys) and all(
                a <= b or b <= a for a, b in zip(keys, other, strict=True)
            ):
                return entry
        return None

    def relevant(self, text: str) -> dict[str, str]:
        """arabic -> translation for the usable entries that occur in ``text``.

        This is what a prompt sees: only the terms of its own chunk, so the
        prompts stay small however large the glossary grows, and a chunk's
        cache key changes only when ITS terms change. Terms are found by
        lemma, not substring (``term_match.py``): ``حد`` is not found in
        ``حدثنا``, and inside a longer term the shorter one does not count.
        """
        if self._index is None:
            self._index = TermIndex(
                {key: e.arabic for key, e in self.entries.items() if not e.ignore and e.translation}
            )
        found = self._index.find(text)
        return {
            entry.arabic: entry.translation
            for key, entry in sorted(self.entries.items())
            if key in found
        }

    def __len__(self) -> int:
        return sum(1 for e in self.entries.values() if not e.ignore)
