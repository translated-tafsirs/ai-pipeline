"""HTML -> Markdown for QUL tafsir text: a markdownify converter tuned for it.

``qul_tafsir.TafsirEntry.to_markdown`` calls :func:`markdownify` from here,
so the pipeline gets this behaviour through the loader's own API.

What it does differently from stock markdownify:

* ``[[...]]`` editorial footnotes can be removed first (``strip_footnotes``);
  they are manuscript variants and references, not the mufassir's words.
* as-Saadi hard-wraps its paragraphs: an *indented* line break continues the
  sentence (becomes a space), a *flush* one starts a new paragraph.
* inline ``<span>`` tags (``qpc-hafs`` Quran quotes, ``blue``/``brown``
  markers) keep their text and never glue two words together.
* nothing is backslash-escaped: the text is Arabic prose, and ``\\*`` or
  ``\\_`` would only be copied into translations.
* every paragraph is one line; paragraphs are separated by one blank line,
  which is what the chunker splits on first.
* headings are ATX (``### ...``); ``<b>`` becomes ``**...**``.

Must not import ``tafsir_flow.qul_tafsir`` (that module imports this one).
"""

from __future__ import annotations

import re

from markdownify import ATX, MarkdownConverter

__all__ = ["TafsirMarkdownConverter", "markdownify", "remove_footnotes"]

_FOOTNOTE_OPEN = "[["
_FOOTNOTE_CLOSE = "]]"

# A private-use character marks "paragraph break here" while markdownify
# collapses whitespace; it never occurs in the sources.
_BREAK = ""
_FLUSH_NEWLINE = re.compile(r"\r?\n(?=\S)")
_BREAKS = re.compile(rf"\s*{_BREAK}[\s{_BREAK}]*")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?،؛؟])")
_EMPTY_PARAGRAPH = re.compile(r"^(?:#{1,6}|\*\*|\*\*\s*\*\*)?$")


def remove_footnotes(text: str) -> str:
    """Drop editorial footnotes written as ``[[...]]``.

    Nested footnotes go with their parent. An unclosed ``[[`` keeps the text
    after it (better to translate a stray note than lose the rest of the
    passage); only the marker is dropped. A stray ``]]`` is dropped too.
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
        out.append(text[start:].replace(_FOOTNOTE_OPEN, " ").replace(_FOOTNOTE_CLOSE, " "))
    return "".join(out)


class TafsirMarkdownConverter(MarkdownConverter):
    """markdownify converter for QUL tafsir HTML (see module docstring)."""

    class Options(MarkdownConverter.DefaultOptions):
        heading_style = ATX
        escape_asterisks = False
        escape_underscores = False
        escape_misc = False
        wrap = True  # collapse whitespace inside text; breaks come from _BREAK
        wrap_width = None
        strip_footnotes = False

    def convert(self, html: str) -> str:
        if self.options["strip_footnotes"]:
            html = remove_footnotes(html)
        return super().convert(_FLUSH_NEWLINE.sub(_BREAK, html))

    def convert_span(self, el, text, parent_tags):
        # Spans sit flush against neighbouring words ("{15}</span>ثم").
        return f" {text} " if text.strip() else text

    def convert_hN(self, n, el, text, parent_tags):  # noqa: N802 (markdownify's name)
        return super().convert_hN(n, el, text.replace(_BREAK, " "), parent_tags)

    def convert__document_(self, el, text, parent_tags):
        text = _BREAKS.sub("\n\n", text)
        paragraphs = []
        for block in _PARAGRAPH_SPLIT.split(text):
            line = _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(block.split()))
            if not _EMPTY_PARAGRAPH.match(line):
                paragraphs.append(line)
        return "\n\n".join(paragraphs)


def markdownify(html: str, **options) -> str:
    """Drop-in for ``markdownify.markdownify`` using the tafsir converter."""
    return TafsirMarkdownConverter(**options).convert(html)
