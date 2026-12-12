"""Chunking service: passages -> LLM-budget chunks.

Uses `Chonkie <https://github.com/feyninc/chonkie>`_ ``RecursiveChunker``
with custom, Arabic-aware rules. Recursive chunking tries the rule levels
in order and only falls to the next level when a piece still doesn't fit:

1. paragraph breaks (blank lines / newlines)
2. sentence enders — INCLUDING Arabic ones the default rules miss:
   "." , "؟" (question), "!" (exclamation), "؛" (semicolon)
3. clause separators ("،" Arabic comma, ",", ";", ":")
4. whitespace
5. characters (last resort)

Result: every chunk fits the character budget AND ends at a sentence or
clause boundary, which keeps translations coherent and lets the exporter
re-join chunk translations with spaces.
"""

from __future__ import annotations

from chonkie import RecursiveChunker
from chonkie.types import RecursiveLevel, RecursiveRules

from tafsir_flow.settings import ChunkerConfig


def _arabic_rules() -> RecursiveRules:
    """Rule levels described in the module docstring, as chonkie wants them."""
    return RecursiveRules(
        levels=[
            # 1. paragraphs / line breaks (delimiter stays with the previous piece)
            RecursiveLevel(
                delimiters=["\n\n", "\r\n", "\n"], whitespace=False, include_delim="prev"
            ),
            # 2. sentences: Latin dot + Arabic question/exclamation/semicolon
            RecursiveLevel(delimiters=[".", "؟", "!", "؛"], whitespace=False, include_delim="prev"),
            # 3. clauses
            RecursiveLevel(delimiters=["،", ",", ";", ":"], whitespace=False, include_delim="prev"),
            # 4. words, 5. characters
            RecursiveLevel(whitespace=True),
            RecursiveLevel(whitespace=False),
        ]
    )


class DocumentChunker:
    """Split one passage's text into chunk-sized pieces."""

    def __init__(self, config: ChunkerConfig) -> None:
        self.config = config
        # tokenizer="character" -> budgets count characters, no HF tokenizer needed
        self._chunker = RecursiveChunker(
            tokenizer="character",
            chunk_size=config.chunk_chars,
            rules=_arabic_rules(),
            min_characters_per_chunk=config.min_chars,
        )

    def split(self, text: str) -> list[str]:
        """Return the chunks of ``text`` (single chunk if it already fits)."""
        text = text.strip()
        if not text:
            return []
        return [chunk.text for chunk in self._chunker(text)]
