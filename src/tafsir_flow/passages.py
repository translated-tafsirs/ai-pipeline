"""Bridge between the vendored QUL loader and pipeline data types.

Two jobs:
1. Turn QUL ``TafsirEntry`` objects into ``Passage`` documents (with the
   Quran verse text of the range attached when a script file is given).
2. Rebuild a passage translation from its chunks, keeping paragraphs.

Source text is Markdown from ``TafsirEntry.to_markdown`` (see
``tafsir_flow.markdown``): blank-line paragraphs, ``#`` headings, ``**bold**``.
"""

from __future__ import annotations

from tafsir_flow.qul_tafsir import AyahCollection
from tafsir_flow.schemas import Chunk, Passage


def build_passages(collection: AyahCollection, source_name: str) -> list[Passage]:
    """One Passage per unique TafsirEntry (grouped ayah ranges stay grouped).

    The text is the entry's Markdown (``TafsirEntry.to_markdown``, backed by
    :mod:`tafsir_flow.markdown`) with the editors' ``[[...]]`` footnotes
    removed.
    """
    passages: list[Passage] = []
    for entry in collection.unique_tafsir_entries(source_name):
        text = entry.to_markdown(strip_footnotes=True)
        verses = _verses_of(collection, entry.ayah_keys)
        passages.append(
            Passage(
                passage_id=f"{source_name}:{entry.group_key}",
                source_name=source_name,
                group_key=entry.group_key,
                ayah_keys=tuple(entry.ayah_keys),
                text=text,
                verses=verses,
            )
        )
    return passages


def _verses_of(collection: AyahCollection, ayah_keys: tuple[str, ...]) -> str:
    """Quran text of the range, one ayah per line ("2:255: ...").

    Empty string when no script was loaded or the ayah has no text —
    prompts handle that with a placeholder.
    """
    lines = []
    for key in ayah_keys:
        ayah = collection[key]
        if ayah.text:
            lines.append(f"{key}: {ayah.text}")
    return "\n".join(lines)


def join_translation(chunks: list[Chunk]) -> str:
    """Rebuild a passage-level translation from its ordered chunks.

    The chunker cuts at paragraph breaks first and keeps the delimiter at
    the end of the chunk, so a chunk whose source ends with a newline ends
    a paragraph: join after it with a blank line. Otherwise the chunk was
    cut mid-paragraph on a sentence boundary: join with a space.
    """
    ordered = sorted(chunks, key=lambda c: c.index)
    out = ""
    ends_paragraph = False
    for chunk in ordered:
        translation = chunk.translation.strip()
        if translation:
            if out:
                out += "\n\n" if ends_paragraph else " "
            out += translation
            ends_paragraph = False
        # An untranslated chunk keeps a pending break from the one before.
        ends_paragraph = ends_paragraph or chunk.text.endswith("\n")
    return out
