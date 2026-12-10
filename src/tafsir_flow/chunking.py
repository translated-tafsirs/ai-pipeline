"""SmartChunker: two-layer chunking for long semantic text.

Layer 1 — boundaries: wtpsplit (SaT, "Segment Any Text") neural segmentation
when installed (robust across ~85 languages incl. Arabic, doesn't rely on
punctuation), else a recursive splitter with sentence-aware separators.
Layer 2 — packing: sentences are packed into chunks under the configured
character budget with sentence overlap.

The same machinery backs the GLiNER encoder-window packing in gliner_runtime.
The models are LRU-cached so repeated runs don't reload weights.
"""

from __future__ import annotations

import re
from functools import lru_cache

from loguru import logger

from tafsir_flow.settings import ChunkerConfig
from tafsir_flow.suppress import suppress_library_noise

# split after sentence enders (Arabic ؟ ؛ and Latin . ! ?), newlines kept
_SENTENCE_END_RE = re.compile(r"(?<=[.؟!؛\n])\s+")


@lru_cache(maxsize=4)
def _load_sat(model_name: str):
    """Load a wtpsplit SaT model once per model name (LRU)."""
    suppress_library_noise()
    from wtpsplit import SaT  # heavy import, guarded

    return SaT(model_name)


class SmartChunker:
    """Splits long text into paragraph-grade chunks under `chunk_chars`."""

    def __init__(self, config: ChunkerConfig | None = None):
        self.cfg = config or ChunkerConfig()
        self._wtpsplit_broken = False  # don't retry a failing backend every call

    # ------------------------------------------------------------------ API

    def split(self, text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []
        if len(text) <= self.cfg.chunk_chars:
            return [text]
        segments = self._segments(text)
        return self._pack(segments)

    # ------------------------------------------------------------ internals

    def _segments(self, text: str) -> list[str]:
        """Sentence/paragraph boundaries via wtpsplit, else splitter fallback."""
        if self.cfg.engine in ("auto", "wtpsplit") and not self._wtpsplit_broken:
            try:
                sat = _load_sat(self.cfg.wtpsplit_model)
                segments = [s.strip() for s in sat.split(text) if s and s.strip()]
                logger.debug("wtpsplit produced {} segment(s)", len(segments))
                return segments
            except ImportError:
                logger.info(
                    "wtpsplit not installed (`pip install 'tafsir-flow[chunker]'`); "
                    "falling back to semantic-text-splitter."
                )
                self._wtpsplit_broken = True
            except Exception as exc:  # model download failure etc.
                logger.warning("wtpsplit failed ({}); using splitter fallback.", exc)
                self._wtpsplit_broken = True
        return self._fallback_segments(text)

    def _fallback_segments(self, text: str) -> list[str]:
        """Sentence-boundary segmentation honoring Arabic (؟ ؛ !) and Latin (.)
        enders plus newlines; `_pack` then merges to the budget with overlap.
        A single sentence longer than the budget becomes its own (oversized)
        chunk — GLiNER windows and the LLM budget handle it downstream."""
        segments = _SENTENCE_END_RE.split(text)
        return [s.strip() for s in segments if s and s.strip()]

    def _pack(self, segments: list[str]) -> list[str]:
        """Greedily pack segments into chunks <= chunk_chars with sentence overlap."""
        overlap = min(self.cfg.overlap_sentences, max(len(segments) - 1, 0))
        chunks: list[str] = []
        buf: list[str] = []
        size = 0
        for segment in segments:
            add = len(segment) + (1 if buf else 0)
            if buf and size + add > self.cfg.chunk_chars:
                chunks.append(" ".join(buf))
                buf = list(buf[len(buf) - overlap:]) if overlap else []
                size = sum(len(s) for s in buf) + max(len(buf) - 1, 0)
                add = len(segment) + (1 if buf else 0)
            buf.append(segment)
            size += add
        if buf:
            chunks.append(" ".join(buf))
        return chunks
