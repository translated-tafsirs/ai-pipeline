"""Build Passage/Chunk documents from the user's QUL AyahCollection.

Passage  = one unique TafsirEntry (grouped ayah range) — translated once.
Chunk    = a SmartChunker piece of one passage — the unit the flow processes.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from loguru import logger

from tafsir_flow.schemas import Chunk, Passage

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tafsir_flow.qul_tafsir import AyahCollection


def build_passages(
    collection: AyahCollection,
    source_name: str,
    verse_text_by_key: dict[str, str] | None = None,
) -> list[Passage]:
    """Turn unique tafsir entries into Passage documents, in Quran order.

    The optional verse-text map (from a QUL Quran script file) attaches the
    Arabic verses each passage comments on, giving every prompt full context.
    """
    verse_text_by_key = verse_text_by_key or {}
    passages: list[Passage] = []
    for entry in collection.unique_tafsir_entries(source_name):
        verses = "\n".join(
            f"{key} — {verse_text_by_key[key]}"
            for key in entry.ayah_keys
            if key in verse_text_by_key and verse_text_by_key[key]
        )
        passages.append(
            Passage(
                passage_id=f"{source_name}:{entry.group_key}",
                source_name=source_name,
                group_key=entry.group_key,
                ayah_keys=tuple(entry.ayah_keys),
                text=entry.text,
                verses=verses,
            )
        )
    logger.info(
        "Built {} passage(s) from source '{}' ({} ayah(s) covered)",
        len(passages), source_name, len(collection),
    )
    return passages


def chunk_passages(passages: Iterable[Passage], splitter) -> list[Chunk]:
    """Split each passage into ordered chunks (single chunk when short enough)."""
    chunks: list[Chunk] = []
    for passage in passages:
        pieces = splitter.split(passage.text) or [passage.text]
        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{passage.passage_id}#c{index}",
                    passage_id=passage.passage_id,
                    index=index,
                    text=piece,
                    context_ref=passage.context_ref,
                    verses=passage.verses,
                )
            )
    logger.info("Chunked {} passage(s) into {} chunk(s)", len(passages), len(chunks))
    return chunks
