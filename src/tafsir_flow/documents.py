"""Bridge between the vendored QUL loader and pipeline data types.

Two jobs:
1. Turn QUL ``TafsirEntry`` objects into ``Passage`` documents (with the
   Quran verse text of the range attached when a script file is given).
2. Keep source text clean before chunking: drop the editors' ``[[...]]``
   footnotes and turn the QUL HTML into paragraphs (blank-line separated,
   ``### `` headings) so the LLM translates prose, not markup, and the
   output keeps the source's paragraph structure.
"""

from __future__ import annotations

import html
import re

from tafsir_flow.qul_tafsir import AyahCollection

from .schemas import Chunk, Passage

_TAG = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", re.IGNORECASE | re.DOTALL)
_BLOCK_TAG = re.compile(
    r"</?(?:p|div|br|li|ul|ol|blockquote|section|article|tr|table|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?\u060C\u061B\u061F])")
_FOOTNOTE_OPEN = "[["
_FOOTNOTE_CLOSE = "]]"


def remove_footnotes(text: str) -> str:
    """Drop editorial footnotes written as ``[[...]]``.

    QUL editions (Ibn Kathir, al-Tabari, al-Baghawi, Ibn Uthaymeen) carry
    tens of thousands of these: manuscript variants ("في د: ..."), hadith
    references, editor remarks. They are not the mufassir's words, so the
    model should neither translate them nor be checked against them.

    Nested footnotes are removed with their parent. An unclosed ``[[``
    keeps the text after it (better to translate a stray note than to lose
    the rest of a passage); only the marker itself is dropped. A stray
    ``]]`` with no opener is dropped as well.
    """
    if _FOOTNOTE_OPEN not in text and _FOOTNOTE_CLOSE not in text:
        return text
    out: list[str] = []
    depth = 0
    start = 0  # where the outermost open footnote began
    i = 0
    n = len(text)
    while i < n:
        pair = text[i : i + 2]
        if pair == _FOOTNOTE_OPEN:
            if depth == 0:
                start = i
            depth += 1
            i += 2
        elif pair == _FOOTNOTE_CLOSE:
            if depth:
                depth -= 1
                if depth == 0:
                    out.append(" ")
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    if depth:  # unclosed: keep the tail, minus the markers
        tail = text[start:].replace(_FOOTNOTE_OPEN, " ").replace(_FOOTNOTE_CLOSE, " ")
        out.append(tail)
    return "".join(out)


def strip_html(text: str) -> str:
    """HTML tafsir text -> light Markdown that keeps the paragraph structure.

    * ``<p>``/``<div>``/``<br>``/list items become paragraph breaks
      (as-Saadi uses one ``<div>`` per paragraph, the others ``<p>``);
    * ``<h1>``..``<h6>`` become ``### heading`` lines;
    * inline tags (``<span class="qpc-hafs">``, ``<b>`` ...) are dropped,
      keeping their text;
    * inside a paragraph all whitespace, including the hard line wraps
      some sources use, collapses to single spaces;
    * paragraphs are separated by exactly one blank line, which the
      chunker splits on first.

    Stdlib only, and deliberately minimal Markdown: headings are the only
    markup the LLM sees, so it has little punctuation to copy.
    """
    text = _HEADING.sub(
        lambda m: "\n\n### " + _TAG.sub(" ", m.group(2)).replace("\n", " ") + "\n\n", text
    )
    text = _BLOCK_TAG.sub("\n\n", text)
    text = html.unescape(_TAG.sub(" ", text))
    paragraphs = []
    for block in _PARAGRAPH_SPLIT.split(text):
        line = _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(block.split()))
        if line and line != "###":
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def clean_source(text: str, *, html_enabled: bool = True) -> str:
    """Footnotes out first (they may contain tags), then HTML -> paragraphs."""
    text = remove_footnotes(text)
    return strip_html(text) if html_enabled else text.strip()


def build_passages(
    collection: AyahCollection, source_name: str, *, strip_html_enabled: bool = True
) -> list[Passage]:
    """One Passage per unique TafsirEntry (grouped ayah ranges stay grouped)."""
    passages: list[Passage] = []
    for entry in collection.unique_tafsir_entries(source_name):
        text = clean_source(entry.text, html_enabled=strip_html_enabled)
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
