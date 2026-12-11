"""Bridge between the vendored QUL loader and pipeline data types.

Two jobs:
1. Turn QUL ``TafsirEntry`` objects into ``Passage`` documents (with the
   Quran verse text of the range attached when a script file is given).
2. Keep source text clean: QUL entries may embed HTML, which we strip
   *before* chunking so the LLM translates prose, not markup.
"""

from __future__ import annotations

import html
import re

from tafsir_flow.qul_tafsir import AyahCollection

from .schemas import Chunk, Passage

_TAG = re.compile(r"<[^>]+>")
_BLANK_LINES = re.compile(r"\n{3,}")


def strip_html(text: str) -> str:
    """Remove tags and entity references, collapse excess blank lines.

    Stdlib-only on purpose (no markdownify dependency): tafsir HTML in
    practice is simple (<p>, <em>, <br>), and we want the LLM input to be
    plain prose — not markdown punctuation it might copy into the output.
    """
    text = html.unescape(_TAG.sub(" ", text))
    return _BLANK_LINES.sub("\n\n", text).strip()


def build_passages(
    collection: AyahCollection, source_name: str, *, strip_html_enabled: bool = True
) -> list[Passage]:
    """One Passage per unique TafsirEntry (grouped ayah ranges stay grouped)."""
    passages: list[Passage] = []
    for entry in collection.unique_tafsir_entries(source_name):
        text = strip_html(entry.text) if strip_html_enabled else entry.text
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

    Chunks split on sentence boundaries, so a plain space join reassembles
    the prose. (Caveat, documented in the README: a passage chunked into
    N pieces loses intra-passage paragraph breaks.)
    """
    ordered = sorted(chunks, key=lambda c: c.index)
    return " ".join(c.translation.strip() for c in ordered if c.translation.strip())
