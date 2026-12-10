"""Term extraction service: ONE GLiNER2 adapter for both pipeline sides.

This replaces the previous two-model GLiNER setup. GLiNER2 is a schema-
conditioned zero-shot extractor: you give it a set of entity labels (with
optional descriptions) and it finds matching spans in any language the
checkpoint covers. We use it twice on the SAME terms taxonomy:

* **source side** (Arabic tafsir) — before translation, to propose glossary
  terms.
* **target side** (the English translation) — after translation/critique,
  to check that glossary terms actually appear (terminology coverage).

Degraded mode: ``gliner2`` pulls ``transformers`` + torch. When that stack
is not installed, ``load_extractor`` raises ``ModelUnavailable`` and
``TermExtractor.extract`` returns ``[]`` after warning ONCE — the pipeline
continues without glossary support instead of crashing (dry-run, CI).

Known limitation (tracked in the README): these checkpoints are trained on
modern web text; Classical Arabic tafsir is out-of-distribution. Budget for
a golden-set evaluation before trusting the labels.
"""

from __future__ import annotations

import warnings
from collections import Counter
from functools import lru_cache

from tafsir_flow.schemas import TermCandidate

# Entity labels per side. Labels stay IDENTICAL on both sides (easy to
# explain and compare); descriptions do the language-specific tuning.
# GLiNER2 matches labels as-is, so keep them plain nouns.
SOURCE_SCHEMA: dict[str, str] = {
    "person": "a named person: prophet, companion, scholar, narrator",
    "place": "a named place or tribe homeland",
    "tribe": "a tribe, clan, or people",
    "book": "a named written work or scripture",
    "school": "a school of thought, sect, or legal school",
    "divine name": "a name or epithet of God",
}

TARGET_SCHEMA: dict[str, str] = {
    label: description for label, description in SOURCE_SCHEMA.items()
}


class ModelUnavailable(RuntimeError):
    """Raised when the gliner2 ML stack (transformers/torch) is missing."""


@lru_cache(maxsize=4)
def load_extractor(repo: str):
    """Load a GLiNER2 extractor, once per repo per process.

    The import happens here (not at module top) because gliner2's model
    path needs transformers+torch; everything else in the pipeline must
    stay importable without them.
    """
    try:
        from gliner2 import GLiNER2  # noqa: PLC0415 — deliberately lazy
    except ImportError as exc:
        raise ModelUnavailable(
            "GLiNER2 requires the ML stack. Install it with: pip install 'tafsir-flow[ner]'"
        ) from exc
    # transformers/hub can be chatty; their warnings are noise for users
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GLiNER2.from_pretrained(repo)


class TermExtractor:
    """Zero-shot term extraction for one side of the pipeline."""

    def __init__(self, repo: str, threshold: float, schema: dict[str, str]) -> None:
        self.repo = repo
        self.threshold = threshold
        self.schema = schema
        self._degraded = False  # flipped after the first ModelUnavailable

    @property
    def available(self) -> bool:
        """False when running without the ML stack (degraded mode)."""
        try:
            load_extractor(self.repo)
            return True
        except ModelUnavailable:
            return False

    def extract(self, text: str) -> list[str]:
        """Term spans found in ``text``, deduplicated, input order preserved.

        Returns [] in degraded mode (after one warning), never raises.
        """
        if self._degraded:
            return []
        try:
            model = load_extractor(self.repo)
        except ModelUnavailable as exc:
            self._degraded = True
            warnings.warn(
                f"Term extraction disabled for this run: {exc}",
                stacklevel=2,
            )
            return []
        raw = model.extract_entities(
            text,
            entity_types=list(self.schema),
            threshold=self.threshold,
        )
        return _spans(raw)


def count_terms(occurrences: list[str], max_terms: int) -> list[TermCandidate]:
    """Collapse per-chunk term lists into counted candidates, capped.

    Sorting: most frequent first (glossary prompt prioritizes them), then
    alphabetically for determinism.
    """
    counts = Counter(occurrences)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [TermCandidate(term=term, count=count) for term, count in ranked[:max_terms]]


def _spans(raw: dict) -> list[str]:
    """Normalize whatever extract_entities returned to a flat list of strings.

    GLiNER2's result is a dict of label -> matches; depending on version and
    flags a match may be a str, a (text, score) tuple, or a dict. Handle all
    three defensively — the pipeline only needs the span text.
    """
    spans: list[str] = []
    seen: set[str] = set()
    for matches in (raw or {}).values():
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
