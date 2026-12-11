"""Pydantic schemas shared by prompts, nodes, and the LLM structured-output layer.

Three families of models live here:

1. **LLM response models** (``Glossary`` / ``Critique`` / ``TafsirTranslation``)
   are referenced from .prompt frontmatter (``response_model: Critique``) and
   enforced by instructor — the LLM literally cannot return the wrong shape.
2. **Pipeline documents** (``Passage`` / ``Chunk`` / ``TermCandidates``) are the
   data that flows through the shared store.
3. ``Problem`` extends the critic's draft with the chunk it belongs to, which
   is what the aggregator merges and the reviewer consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- LLM schemas


class TermPair(BaseModel):
    arabic: str
    translation: str
    note: str = ""


class Glossary(BaseModel):
    """Response of the term_translator prompt."""

    terms: list[TermPair] = Field(default_factory=list)

    def as_dict(self) -> dict[str, str]:
        return {t.arabic: t.translation for t in self.terms}


class TafsirTranslation(BaseModel):
    """Response of the translator prompt (wraps free text to force clean output)."""

    translation: str = ""


class ProblemDraft(BaseModel):
    """One problem as produced by the critic prompt (no chunk stamp yet)."""

    kind: Literal["faithfulness", "terminology", "number", "reference", "style", "other"] = "other"
    severity: Literal["minor", "major"] = "major"
    quote: str = Field(default="", description="Exact offending span from the translation")
    explanation: str = ""
    suggestion: str = ""


class Critique(BaseModel):
    """Response of the critic prompt."""

    problems: list[ProblemDraft] = Field(default_factory=list)


class Problem(ProblemDraft):
    """A problem stamped with the chunk it belongs to (aggregator input).

    ``round`` records which review round produced it (0 = the initial pass).
    It is pipeline state, not prompt content — the critic stamps it after the
    LLM responds, and checkpoint resume uses it to tell this round's
    critiques apart from a previous round's stale ones.
    """

    chunk_id: str = ""
    round: int = 0

    def dedupe_key(self) -> tuple:
        return (self.chunk_id, self.kind, self.quote.strip(), self.explanation.strip())


# ---------------------------------------------------------------- store documents


@dataclass
class Passage:
    """One translatable unit: a unique QUL TafsirEntry (a grouped ayah range)."""

    passage_id: str                 # "<source_name>:<group_key>"
    source_name: str
    group_key: str
    ayah_keys: tuple[str, ...]
    text: str
    verses: str = ""                # Quran text of the range ("" if script absent)

    @property
    def context_ref(self) -> str:
        if len(self.ayah_keys) == 1:
            return self.ayah_keys[0]
        return f"{self.ayah_keys[0]}-{self.ayah_keys[-1]}"

    def as_prompt_dict(self) -> dict:
        """Only the fields prompts need (keeps templates decoupled from QUL)."""
        return {"context_ref": self.context_ref, "verses": self.verses}


@dataclass
class Chunk:
    """One chunk of a passage: the unit every batch node actually processes.

    ``review_round`` is pipeline state for checkpoint resume: the review
    round that last rewrote the translation (-1 = never reviewed). It lets
    the reviewer skip chunks it already revised this round after a crash.
    """

    chunk_id: str                   # "<passage_id>#c<index>"
    passage_id: str
    index: int
    text: str
    translation: str = ""
    context_ref: str = ""
    verses: str = ""
    review_round: int = -1

    def as_prompt_dict(self) -> dict:
        return {"text": self.text, "translation": self.translation}


@dataclass
class TermCandidate:
    """One extracted term with how often it occurred."""

    term: str
    count: int


@dataclass
class TermCandidates:
    """Extracted terms for one passage/context — what the glossary prompt sees.

    Passed to templates as ``terms``; Jinja resolves ``terms.context_ref`` and
    ``terms.candidates`` as attributes.
    """

    context_ref: str
    candidates: list[TermCandidate] = field(default_factory=list)


# .prompt frontmatter -> response_model classes (instructor structured output)
RESPONSE_MODELS: dict[str, type[BaseModel]] = {
    "Glossary": Glossary,
    "Critique": Critique,
    "TafsirTranslation": TafsirTranslation,
}


def response_model(name: str | None) -> type[BaseModel] | None:
    """Resolve frontmatter's ``response_model:`` name to the pydantic class."""
    if name is None:
        return None
    try:
        return RESPONSE_MODELS[name]
    except KeyError:
        raise KeyError(
            f"Unknown response_model '{name}' in prompt frontmatter. "
            f"Known: {sorted(RESPONSE_MODELS)}"
        ) from None
