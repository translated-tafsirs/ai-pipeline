"""Term extraction service: ONE GLiNER2 adapter for both pipeline sides.

GLiNER2 is a schema-conditioned zero-shot extractor: you give it entity
labels (with descriptions) and it finds matching spans in any language the
checkpoint covers. The pipeline uses it twice on the SAME schema:

* **source side** (Arabic tafsir) — before translation, to propose glossary
  terms.
* **target side** (the translation) — after translation/critique, to check
  that glossary terms actually appear (terminology coverage; catches
  morphological variants that plain substring matching would miss).

The schema is a SINGLE label, ``"term"``, tuned against the real model on
Al-Fatiha tafsir chunks: it returns clean multi-word phrases like
``مالك يوم الدين`` and ``مصحف القرآن`` — exactly what a glossary needs —
whereas fine-grained labels (person / place / book / ...) fragmented the
same spans. It is a plain dict: a multi-label experiment is a two-line edit.

Verified return shape of ``extract_entities`` — one dict per text, top
level ``"entities"`` mapping label -> matches (confirmed in gliner2's
runtime and against the live GLiNER2.5 model)::

    {'entities': {'term': ['الرحمن', 'الله تعالى']}}

``_spans`` unwraps that envelope and flattens the per-match variants
(str, (text, score) tuple, dict) to plain span strings. ``count_terms``
counts by NORMALIZED form, so diacritic variants of a term merge across
chunks instead of splitting the glossary.

Degraded mode: ``gliner2``'s model path needs ``transformers`` + torch.
When that stack is missing, ``load_extractor`` raises ``ModelUnavailable``
and ``TermExtractor.extract`` returns ``[]`` after warning ONCE (loguru) —
the pipeline continues glossary-less instead of crashing (dry-run, CI).
"""

from __future__ import annotations

import threading
import warnings
from collections import Counter
from functools import lru_cache
from threading import Lock

from loguru import logger

from tafsir_flow.arabic import normalize_term
from tafsir_flow.schemas import TermCandidate

_MODEL_LOCK = Lock()
# Entity labels per side. Labels stay IDENTICAL on both sides (easy to
# explain and compare); descriptions do the language-specific tuning.
# GLiNER2 matches labels as-is, so keep the label a plain noun.
SOURCE_SCHEMA: dict[str, str] = {
    "term": (
        "A significant religious, theological, Quranic, "
        "historical, or linguistic term or expression. "
        "Include names, titles, divine attributes, names of "
        "scriptures and books, technical concepts, and "
        "distinctive expressions that may require consistent "
        "translation. Exclude ordinary descriptive language."
    )
}

TARGET_SCHEMA: dict[str, str] = {
    label: description for label, description in SOURCE_SCHEMA.items()
}


class ModelUnavailable(RuntimeError):
    """Raised when the gliner2 ML stack (transformers/torch) is missing."""


@lru_cache(maxsize=4)
def _load_extractor(repo: str):
    """Load a GLiNER2 extractor, once per repo per process.

    The import happens here (not at module top) because gliner2's model
    path needs transformers+torch; everything else in the pipeline must
    stay importable without them.
    """
    try:
        from gliner2 import AutoExtractor  # noqa: PLC0415 — deliberately lazy
    except ImportError as exc:
        raise ModelUnavailable(
            "GLiNER2 requires the ML stack. Install it with: pip install 'tafsir-flow[ner]'"
        ) from exc
    # transformers/hub can be chatty; their warnings are noise for users
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AutoExtractor.from_pretrained(repo)


def load_extractor(repo: str):
    """Model load behind a lock: parallel ``to_thread`` extractions would
    otherwise race inside lru_cache on first use."""
    with _MODEL_LOCK:
        return _load_extractor(repo)


class TermExtractor:
    """Zero-shot term extraction for one side of the pipeline."""

    def __init__(self, repo: str, threshold: float, schema: dict[str, str]) -> None:
        self.repo = repo
        self.threshold = threshold
        self.schema = schema
        # degraded flip is guarded: parallel to_thread extractions must not
        # all warn before the first one sets the flag
        self._degraded = threading.Event()

    @property
    def available(self) -> bool:
        """False when running without the ML stack (degraded mode)."""
        if self._degraded.is_set():
            return False
        try:
            load_extractor(self.repo)
            return True
        except ModelUnavailable:
            self._degraded.set()
            return False

    def extract(self, text: str) -> list[str]:
        """Term spans found in ``text``, deduplicated, input order preserved.

        Returns [] in degraded mode (after one warning), never raises.
        """
        if self._degraded.is_set():
            return []
        try:
            model = load_extractor(self.repo)
        except ModelUnavailable as exc:
            # warn exactly once even under parallel extraction
            if not self._degraded.is_set():
                self._degraded.set()
                logger.warning("Term extraction disabled for this run: {}", exc)
            return []
        raw = model.extract_entities(
            text,
            entity_types=list(self.schema),
            threshold=self.threshold,
        )
        return _spans(raw)


def count_terms(occurrences: list[str], max_terms: int) -> list[TermCandidate]:
    """Collapse per-chunk term lists into counted candidates, capped.

    Counting is keyed on the NORMALIZED form (no diacritics, NFKC, lower),
    so the same term extracted with slightly different surface forms across
    chunks counts together; the displayed term is the most frequent raw
    surface. Sorting: most frequent first (the glossary prompt prioritizes
    high-frequency terms), then alphabetically for determinism.
    """
    totals: Counter[str] = Counter()              # normalized key -> count
    surface_counts: dict[str, Counter[str]] = {}  # normalized key -> raw forms
    for surface in occurrences:
        key = normalize_term(surface)
        if not key:
            continue
        totals[key] += 1
        surface_counts.setdefault(key, Counter())[surface] += 1
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        TermCandidate(term=surface_counts[key].most_common(1)[0][0], count=count)
        for key, count in ranked[:max_terms]
    ]


def _spans(raw: dict) -> list[str]:
    """Flatten the verified GLiNER2 result shape to a list of span strings.

    ``extract_entities`` returns ``{'entities': {label: [matches]}}`` — the
    top-level envelope is confirmed in gliner2's runtime formatting (and in
    the Al-Fatiha smoke run); older call paths may return the label dict
    directly, so unwrap only when present. A match may be a str, a
    (text, score) tuple, or a dict with a 'text' key. Order kept, dupes dropped.
    """
    envelope = (raw or {}).get("entities", raw)
    spans: list[str] = []
    seen: set[str] = set()
    for matches in (envelope or {}).values():
        for match in matches or []:
            if isinstance(match, str):
                text = match
            elif isinstance(match, dict):
                text = str(match.get("text", "")).strip()
            elif isinstance(match, (tuple, list)) and match:
                text = str(match[0]).strip()
            else:
                continue
            if text and text not in seen:
                seen.add(text)
                spans.append(text)
    return spans
