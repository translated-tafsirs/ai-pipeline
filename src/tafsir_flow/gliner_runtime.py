"""GLiNER runtime: LRU-cached model loading, warning suppression, and
encoder-window packing for long texts.

`predict_labels` is the single entry point used by the Extractor nodes. Each
Extractor subclass declares its own LABELS class variable; the runtime stays
label-agnostic. When the `ner` extra isn't installed, `ModelUnavailable` is
raised so nodes can degrade gracefully (dry runs, wiring tests).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import ClassVar

from loguru import logger

from tafsir_flow.suppress import suppress_library_noise


class ModelUnavailable(RuntimeError):
    """Raised when gliner/wtpsplit weights (or deps) are not available."""


@lru_cache(maxsize=4)
def load_gliner(model_name: str):
    """Load one GLiNER model per name, cached (models are big; 4 slots is plenty)."""
    suppress_library_noise()
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise ModelUnavailable(
            "gliner is not installed. Run: pip install 'tafsir-flow[ner]'"
        ) from exc
    logger.info("Loading GLiNER model {} (first use downloads weights)...", model_name)
    model = GLiNER.from_pretrained(model_name)
    model.eval()
    return model


def _windows(text: str, budget: int) -> list[tuple[int, str]]:
    """Split text into <=budget-char windows keeping char offsets, on
    sentence-aware boundaries (via semantic-text-splitter's indexed chunks)."""
    if len(text) <= budget:
        return [(0, text)]
    from semantic_text_splitter import TextSplitter

    return [(offset, piece) for offset, piece in TextSplitter(budget).chunk_indices(text)]


def _merge_entities(raw: list[dict]) -> list[dict]:
    """Dedupe entities across window seams: keep the highest-scored span among
    overlapping ones with the same label."""
    ordered = sorted(raw, key=lambda e: (e.get("score", 0.0)), reverse=True)
    kept: list[dict] = []
    for entity in ordered:
        start, end, label = entity["start"], entity["end"], entity["label"]
        if any(
            k["label"] == label and start < k["end"] and end > k["start"] for k in kept
        ):
            continue
        kept.append(entity)
    return sorted(kept, key=lambda e: e["start"])


def predict_labels(
    texts: Sequence[str],
    labels: Sequence[str],
    model_name: str,
    threshold: float = 0.4,
    max_chars_per_pass: int = 1200,
) -> list[list[dict]]:
    """Zero-shot extraction of `labels` from each text.

    Returns one list of entities per input text; each entity is a dict with
    start/end char offsets (global to the text), text, label, score. Long texts
    are processed in windows and merged.
    """
    if not labels:
        raise ValueError("No LABELS configured for this extractor.")
    model = load_gliner(model_name)
    results: list[list[dict]] = []
    for text in texts:
        raw: list[dict] = []
        for offset, window in _windows(text, max_chars_per_pass):
            for entity in model.predict_entities(
                window, list(labels), threshold=threshold, flat_ner=True
            ):
                raw.append({**entity, "start": entity["start"] + offset})
        results.append(_merge_entities(raw))
    return results


class Extractor:
    """Not a flow node — the LABELS base the node layer builds on.

    Subclasses declare LABELS and optionally which GLiNER model/side to use.
    """

    LABELS: ClassVar[tuple[str, ...]] = ()
    MODEL_NAME: ClassVar[str] = ""

    def extract(self, texts: Sequence[str], threshold: float = 0.4) -> list[list[dict]]:
        return predict_labels(
            texts,
            self.LABELS,
            self.MODEL_NAME,
            threshold=threshold,
        )
