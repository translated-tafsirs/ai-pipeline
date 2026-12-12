# Vendored from upload/qul_tafsir.py (the project's QUL loader utility) — kept byte-identical
# except for this header. Source of truth remains the upload; sync when it changes.
"""Loader and data model for Quranic Universal Library (QUL) tafsir JSON files.

Supports:
- Multiple tafsirs attached to each Ayah object.
- Shared TafsirEntry instances across grouped ayah ranges (no duplicated text,
  and every ayah in a range can access the full range).
- Surah:ayah indexing on AyahCollection:
    ayahs[1:5]         -> Ayah for 1:5
    ayahs[1:1, 1:7]    -> list[Ayah] from 1:1 through 1:7 (inclusive)
    ayahs["1:5"]       -> Ayah for 1:5
    ayahs["1:1", "1:7"] -> list[Ayah] from 1:1 through 1:7 (inclusive)
    ayahs[1]           -> list[Ayah] for all loaded ayahs in Surah 1
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, overload
from tafsir_flow.markdown import markdownify as md

_AYAH_KEY_RE = re.compile(r"^(\d+):(\d+)$")
_WORD_KEY_RE = re.compile(r"^(\d+):(\d+):(\d+)$")


def parse_ayah_key(key: str) -> tuple[int, int]:
    """Parse a 'surah:ayah' string into a (surah, ayah) integer tuple."""
    match = _AYAH_KEY_RE.match(key.strip())
    if not match:
        raise ValueError(f"Invalid ayah key {key!r}; expected 'surah:ayah' (e.g. '2:255').")
    return int(match.group(1)), int(match.group(2))


def format_ayah_key(surah: int, ayah: int) -> str:
    """Format (surah, ayah) integers into a 'surah:ayah' string."""
    return f"{surah}:{ayah}"


@dataclass
class TafsirEntry:
    """A single tafsir passage, potentially shared across a range of ayahs."""

    source: str
    text: str
    group_key: str
    ayah_keys: tuple[str, ...]

    @property
    def start_key(self) -> str:
        return self.ayah_keys[0]

    @property
    def end_key(self) -> str:
        return self.ayah_keys[-1]

    @property
    def range(self) -> tuple[str, str]:
        """Return (start_key, end_key) for this tafsir entry."""
        return (self.start_key, self.end_key)

    @property
    def is_range(self) -> bool:
        return len(self.ayah_keys) > 1

    def to_markdown(self, *args, **kwargs):
        return md(self.text, *args, **kwargs)

@dataclass
class Ayah:
    """Represents one ayah with zero or more attached tafsirs."""

    surah: int
    ayah: int
    text: str | None = None
    tafsirs: dict[str, TafsirEntry] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return format_ayah_key(self.surah, self.ayah)

    @property
    def ref(self) -> tuple[int, int]:
        return (self.surah, self.ayah)

    @overload
    def add_tafsir(self, entry_or_source: TafsirEntry) -> TafsirEntry: ...

    @overload
    def add_tafsir(self, entry_or_source: str, text: str) -> TafsirEntry: ...

    def add_tafsir(
        self,
        entry_or_source: TafsirEntry | str,
        text: str | None = None,
    ) -> TafsirEntry:
        """Attach a TafsirEntry, or create a single-ayah entry from (source, text)."""
        if isinstance(entry_or_source, TafsirEntry):
            entry = entry_or_source
        elif isinstance(entry_or_source, str):
            if text is None:
                raise ValueError("Provide `text` when calling add_tafsir(source, text).")
            entry = TafsirEntry(
                source=entry_or_source,
                text=text,
                group_key=self.key,
                ayah_keys=(self.key,),
            )
        else:
            raise TypeError(
                f"Expected TafsirEntry or source name str, got {type(entry_or_source).__name__}."
            )
        self.tafsirs[entry.source] = entry
        return entry

    def get_tafsir(self, source: str) -> TafsirEntry | None:
        """Return the TafsirEntry for the given source, or None."""
        return self.tafsirs.get(source)

    def tafsir_range(self, source: str) -> tuple[str, str]:
        """Return (start_key, end_key) for the given tafsir on this ayah."""
        return self.tafsirs[source].range

    def tafsir_ayah_keys(self, source: str) -> tuple[str, ...]:
        """Return all ayah keys covered by the given tafsir on this ayah."""
        return self.tafsirs[source].ayah_keys


class AyahCollection:
    """Ordered collection of Ayah objects with surah:ayah indexing."""

    def __init__(self, ayahs: dict[tuple[int, int], Ayah] | None = None) -> None:
        self._ayahs: dict[tuple[int, int], Ayah] = {}
        if ayahs:
            for ref in sorted(ayahs):
                self._ayahs[ref] = ayahs[ref]

    def get_or_create(self, surah: int, ayah: int) -> Ayah:
        ref = (surah, ayah)
        if ref not in self._ayahs:
            self._ayahs[ref] = Ayah(surah=surah, ayah=ayah)
        return self._ayahs[ref]

    def add_tafsir(
        self,
        source: str,
        text: str,
        ayahs: str | Ayah | Iterable[str | Ayah],
        *,
        group_key: str | None = None,
    ) -> TafsirEntry:
        """Create one shared TafsirEntry and attach it to one or more ayahs.

        Examples:
            collection.add_tafsir("notes", "...", "1:5")
            collection.add_tafsir("notes", "...", collection[1:5])
            collection.add_tafsir("tr_ibn_kathir", "...", collection[1:2, 1:4])
            collection.add_tafsir("tr_ibn_kathir", "...", ["1:2", "1:3", "1:4"])
        """
        targets: list[str | Ayah]
        if isinstance(ayahs, (str, Ayah)):
            targets = [ayahs]
        else:
            targets = list(ayahs)

        if not targets:
            raise ValueError("Provide at least one ayah or ayah key.")

        refs: set[tuple[int, int]] = set()
        for target in targets:
            if isinstance(target, Ayah):
                refs.add(target.ref)
            elif isinstance(target, str):
                refs.add(parse_ayah_key(target))
            else:
                raise TypeError(f"Expected Ayah or 'surah:ayah' str, got {target!r}.")

        sorted_refs = sorted(refs)
        ayah_keys = tuple(format_ayah_key(s, a) for s, a in sorted_refs)
        resolved_group_key = group_key.strip() if group_key is not None else ayah_keys[0]
        if resolved_group_key not in ayah_keys:
            raise ValueError(
                f"group_key {resolved_group_key!r} must be one of the target ayah_keys {ayah_keys}."
            )

        entry = TafsirEntry(
            source=source,
            text=text,
            group_key=resolved_group_key,
            ayah_keys=ayah_keys,
        )
        for surah, ayah_num in sorted_refs:
            self.get_or_create(surah, ayah_num).add_tafsir(entry)
        return entry

    def add_tafsir_from_qul_json(
        self,
        json_path: str | Path,
        tafsir_name: str | None = None,
    ) -> AyahCollection:
        """Load another QUL tafsir JSON file and attach it to this collection."""
        return load_qul_tafsir(json_path, tafsir_name=tafsir_name, collection=self)

    def add_quran_script_from_qul_json(
        self,
        json_path: str | Path,
    ) -> AyahCollection:
        """Load a QUL Quran script JSON file and attach verse text to this collection."""
        return load_qul_quran_script(json_path, collection=self)

    def unique_tafsir_entries(self, source: str) -> list[TafsirEntry]:
        """Return each distinct TafsirEntry for `source` once, in Quran order.

        Useful for translation pipelines so a grouped tafsir is translated once
        rather than once per ayah in the group.
        """
        seen: set[int] = set()
        entries: list[TafsirEntry] = []
        for ayah in self:
            entry = ayah.tafsirs.get(source)
            if entry is not None and id(entry) not in seen:
                seen.add(id(entry))
                entries.append(entry)
        return entries

    def to_qul_tafsir_dict(self, source: str) -> dict[str, dict[str, object] | str]:
        """Serialize a tafsir source into QUL's grouped JSON dictionary format.

        Main group keys map to {"text": ..., "ayah_keys": [...]};
        other member keys in a group map to the group_key string pointer.
        """
        entries = self.unique_tafsir_entries(source)
        if not entries:
            raise KeyError(f"No tafsir entries found for source {source!r}.")

        unsorted: dict[str, dict[str, object] | str] = {}
        for entry in entries:
            unsorted[entry.group_key] = {
                "text": entry.text,
                "ayah_keys": list(entry.ayah_keys),
            }
            for member_key in entry.ayah_keys:
                if member_key != entry.group_key:
                    unsorted[member_key] = entry.group_key

        return {
            key: unsorted[key]
            for key in sorted(unsorted, key=parse_ayah_key)
        }

    def export_qul_tafsir_json(
        self,
        source: str,
        json_path: str | Path,
        *,
        indent: int = 2,
    ) -> Path:
        """Write a tafsir source to disk in QUL's grouped JSON format (UTF-8)."""
        path = Path(json_path)
        payload = self.to_qul_tafsir_dict(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=indent)
        return path

    def _sorted_refs(self) -> list[tuple[int, int]]:
        return sorted(self._ayahs)

    def _parse_single_index(self, item: slice | str) -> tuple[int, int]:
        if isinstance(item, slice):
            if item.step is not None:
                raise ValueError("Step is not supported in surah:ayah indexing.")
            if not isinstance(item.start, int) or not isinstance(item.stop, int):
                raise TypeError(
                    f"Expected integer surah:ayah slice like [1:5], got [{item.start}:{item.stop}]."
                )
            return (item.start, item.stop)
        if isinstance(item, str):
            return parse_ayah_key(item)
        raise TypeError(f"Unsupported ayah index: {item!r}")

    @overload
    def __getitem__(self, key: str) -> Ayah: ...

    @overload
    def __getitem__(self, key: int) -> list[Ayah]: ...

    @overload
    def __getitem__(self, key: slice) -> Ayah | list[Ayah]: ...

    @overload
    def __getitem__(self, key: tuple[slice | str, slice | str]) -> list[Ayah]: ...

    def __getitem__(self, key: slice | str | int | tuple[slice | str, slice | str]) -> Ayah | list[Ayah]:
        # ayahs[:] -> all ayahs in order
        if isinstance(key, slice) and key.start is None and key.stop is None and key.step is None:
            return [self._ayahs[ref] for ref in self._sorted_refs()]

        # ayahs[1] -> all ayahs in surah 1
        if isinstance(key, int):
            matches = [self._ayahs[ref] for ref in self._sorted_refs() if ref[0] == key]
            if not matches:
                raise KeyError(f"Surah {key} not found in collection.")
            return matches

        # ayahs[1:1, 1:7] or ayahs["1:1", "1:7"] -> inclusive range of ayahs
        if isinstance(key, tuple):
            if len(key) != 2:
                raise ValueError("Range indexing expects two endpoints, e.g. ayahs[1:1, 1:7].")
            start_ref = self._parse_single_index(key[0])
            end_ref = self._parse_single_index(key[1])
            if start_ref > end_ref:
                raise ValueError(
                    f"Range start {format_ayah_key(*start_ref)} is after end {format_ayah_key(*end_ref)}."
                )
            return [
                self._ayahs[ref]
                for ref in self._sorted_refs()
                if start_ref <= ref <= end_ref
            ]

        # ayahs[1:5] or ayahs["1:5"] -> single Ayah
        ref = self._parse_single_index(key)
        if ref not in self._ayahs:
            raise KeyError(f"Ayah {format_ayah_key(*ref)} not found in collection.")
        return self._ayahs[ref]

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            try:
                return parse_ayah_key(item) in self._ayahs
            except ValueError:
                return False
        if isinstance(item, tuple) and len(item) == 2:
            return item in self._ayahs
        return False

    def __len__(self) -> int:
        return len(self._ayahs)

    def __iter__(self) -> Iterator[Ayah]:
        for ref in self._sorted_refs():
            yield self._ayahs[ref]

    def __repr__(self) -> str:
        return f"AyahCollection(ayahs={len(self._ayahs)})"


def _resolve_group_keys(
    group_key: str,
    record: dict,
    pointers_to_group: set[str],
) -> tuple[str, ...]:
    """Collect and sort all ayah keys belonging to a QUL tafsir group record."""
    keys: set[str] = {group_key}
    keys.update(pointers_to_group)

    raw_ayah_keys = record.get("ayah_keys")
    if isinstance(raw_ayah_keys, list):
        for k in raw_ayah_keys:
            if isinstance(k, str) and _AYAH_KEY_RE.match(k.strip()):
                keys.add(k.strip())

    # Fallback for QUL variants that store from_ayah / to_ayah instead of ayah_keys
    from_key = record.get("from_ayah")
    to_key = record.get("to_ayah")
    if isinstance(from_key, str) and isinstance(to_key, str):
        if _AYAH_KEY_RE.match(from_key.strip()) and _AYAH_KEY_RE.match(to_key.strip()):
            s1, a1 = parse_ayah_key(from_key)
            s2, a2 = parse_ayah_key(to_key)
            if s1 == s2 and a1 <= a2:
                for ayah_num in range(a1, a2 + 1):
                    keys.add(format_ayah_key(s1, ayah_num))
            else:
                keys.add(from_key.strip())
                keys.add(to_key.strip())

    sorted_keys = sorted(keys, key=parse_ayah_key)
    return tuple(sorted_keys)


def load_qul_tafsir(
    json_path: str | Path,
    tafsir_name: str | None = None,
    collection: AyahCollection | None = None,
) -> AyahCollection:
    """Load a QUL tafsir JSON file into an AyahCollection.

    Handles QUL's grouped tafsir JSON structure where:
    - Main entries are objects: {"1:1": {"text": "...", "ayah_keys": ["1:1", "1:2"]}}
    - Grouped member entries are string pointers: {"1:2": "1:1"}

    All ayahs in a group point to the exact same TafsirEntry object.
    Pass an existing `collection` to attach additional tafsirs to the same Ayah objects.
    """
    path = Path(json_path)
    source = tafsir_name or path.stem

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected top-level JSON object keyed by 'surah:ayah' in {path}.")

    result = collection if collection is not None else AyahCollection()

    # Pass 1: separate main group objects from string pointer records.
    main_records: dict[str, dict] = {}
    pointers_by_group: dict[str, set[str]] = {}
    plain_text_records: dict[str, str] = {}

    for key, value in raw_data.items():
        if not isinstance(key, str) or not _AYAH_KEY_RE.match(key.strip()):
            continue
        norm_key = key.strip()

        if isinstance(value, dict):
            main_records[norm_key] = value
        elif isinstance(value, str):
            stripped = value.strip()
            if _AYAH_KEY_RE.match(stripped) and stripped in raw_data:
                pointers_by_group.setdefault(stripped, set()).add(norm_key)
            else:
                # Non-pointer string value (e.g. a flat ayah->text JSON export)
                plain_text_records[norm_key] = value

    # Pass 2: build one shared TafsirEntry per group and attach to every ayah in its range.
    for group_key, record in main_records.items():
        text = record.get("text", "")
        if not isinstance(text, str):
            text = str(text)

        group_ayah_keys = _resolve_group_keys(
            group_key,
            record,
            pointers_by_group.get(group_key, set()),
        )
        entry = TafsirEntry(
            source=source,
            text=text,
            group_key=group_key,
            ayah_keys=group_ayah_keys,
        )

        for member_key in group_ayah_keys:
            surah, ayah_num = parse_ayah_key(member_key)
            ayah_obj = result.get_or_create(surah, ayah_num)
            ayah_obj.add_tafsir(entry)

    # Pass 3: attach any flat string records if present.
    for norm_key, text in plain_text_records.items():
        surah, ayah_num = parse_ayah_key(norm_key)
        entry = TafsirEntry(
            source=source,
            text=text,
            group_key=norm_key,
            ayah_keys=(norm_key,),
        )
        ayah_obj = result.get_or_create(surah, ayah_num)
        ayah_obj.add_tafsir(entry)

    return result


def _extract_verse_text(record: dict | str) -> str:
    """Extract Arabic verse text from a QUL Quran script verse record."""
    if isinstance(record, str):
        return record
    text = record.get("text")
    if isinstance(text, str) and text:
        return text
    words = record.get("words")
    if isinstance(words, list):
        ordered = sorted(
            (w for w in words if isinstance(w, dict) and "text" in w),
            key=lambda w: w.get("position", 0),
        )
        return " ".join(str(w["text"]) for w in ordered)
    return ""


def load_qul_quran_script(
    json_path: str | Path,
    collection: AyahCollection | None = None,
) -> AyahCollection:
    """Load a QUL Quran script JSON file and populate `Ayah.text`.

    Supports QUL's ayah-by-ayah dicts (keyed by 'surah:ayah'), word-by-word
    dicts (keyed by 'surah:ayah:word'), and list-of-row exports containing
    'verse_key' / 'ayah_key' or ('surah', 'ayah').
    """
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    result = collection if collection is not None else AyahCollection()

    if isinstance(raw_data, list):
        for row in raw_data:
            if not isinstance(row, dict):
                continue
            key_str = row.get("verse_key") or row.get("ayah_key")
            if isinstance(key_str, str) and _AYAH_KEY_RE.match(key_str.strip()):
                surah, ayah_num = parse_ayah_key(key_str)
            elif isinstance(row.get("surah"), int) and isinstance(row.get("ayah"), int):
                surah, ayah_num = row["surah"], row["ayah"]
            else:
                continue
            result.get_or_create(surah, ayah_num).text = _extract_verse_text(row)
        return result

    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected JSON object or list in {path}.")

    words_by_ayah: dict[tuple[int, int], list[tuple[int, str]]] = {}

    for key, value in raw_data.items():
        if not isinstance(key, str):
            continue
        norm_key = key.strip()

        if _AYAH_KEY_RE.match(norm_key):
            surah, ayah_num = parse_ayah_key(norm_key)
            if isinstance(value, (dict, str)):
                result.get_or_create(surah, ayah_num).text = _extract_verse_text(value)
        else:
            word_match = _WORD_KEY_RE.match(norm_key)
            if word_match:
                surah, ayah_num, word_pos = (
                    int(word_match.group(1)),
                    int(word_match.group(2)),
                    int(word_match.group(3)),
                )
                word_text = value.get("text", "") if isinstance(value, dict) else str(value)
                words_by_ayah.setdefault((surah, ayah_num), []).append((word_pos, str(word_text)))

    for (surah, ayah_num), word_list in words_by_ayah.items():
        word_list.sort(key=lambda pair: pair[0])
        result.get_or_create(surah, ayah_num).text = " ".join(w for _, w in word_list)

    return result


def export_qul_tafsir(
    collection: AyahCollection,
    source: str,
    json_path: str | Path,
    *,
    indent: int = 2,
) -> Path:
    """Export one tafsir source from `collection` to a QUL grouped JSON file."""
    return collection.export_qul_tafsir_json(source, json_path, indent=indent)
