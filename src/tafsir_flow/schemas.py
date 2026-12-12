"""Pydantic schemas shared by prompts, nodes, and the LLM structured-output layer.

Three families of models live here:

1. **LLM response models** (``Glossary`` / ``Critique`` / ``TafsirTranslation``)
   are referenced from .prompt frontmatter (``response_model: Critique``) and
   enforced by instructor — the LLM literally cannot return the wrong shape.
2. **Pipeline documents** (``Passage`` / ``Chunk``) are the data that flows
   through the shared store.
3. ``Problem`` extends the critic's draft with the chunk it belongs to, which
   is what the aggregator merges and the reviewer consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- LLM schemas


class TermPair(BaseModel):
    arabic: str = Field(description="The term exactly as spelled in the text")
    translation: str = Field(description="Its canonical translation")
    note: str = ""


class Glossary(BaseModel):
    """A list of term/translation pairs (the profile's fixed renderings, tests)."""

    terms: list[TermPair] = Field(default_factory=list)

    def as_dict(self) -> dict[str, str]:
        return {t.arabic: t.translation for t in self.terms}


class FoundTerms(BaseModel):
    """Response of the glossary prompt: the NEW terms of one batch, in Arabic."""

    terms: list[str] = Field(
        default_factory=list, description="Each term exactly as spelled in the text"
    )


class Sense(BaseModel):
    """One translation of a glossary term, and when it applies."""

    translation: str = Field(description="The translation in this sense")
    when: str = Field(
        default="", description="How to recognize this sense; empty when the term has one sense"
    )


class TermDecision(BaseModel):
    arabic: str = Field(description="The term exactly as given")
    is_term: bool = Field(default=True, description="False for an ordinary word")
    senses: list[Sense] = Field(default_factory=list)


class TermDecisions(BaseModel):
    """Response of the glossary_decide prompt: one decision per term shown."""

    terms: list[TermDecision] = Field(default_factory=list)


class Uncertainty(BaseModel):
    """A place where the translator had to choose between readings."""

    arabic: str = Field(description="The short Arabic excerpt that is ambiguous")
    rendering: str = Field(default="", description="How it was rendered in the translation")
    reason: str = Field(
        description="Why it is uncertain: pronoun reference, polysemy, unclear name, "
        "doubtful reading, ..."
    )
    alternatives: list[str] = Field(
        default_factory=list, description="Other plausible renderings"
    )


class TafsirTranslation(BaseModel):
    """Response of the translator prompt. ``notes`` comes first so the model
    writes it before the translation; it is not exported."""

    notes: str = Field(
        default="",
        description="Written first, briefly: what in this passage a translation can lose",
    )
    translation: str = Field(default="", description="The translation of the tafsir text only")
    uncertainties: list[Uncertainty] = Field(
        default_factory=list,
        description="Genuine ambiguities only; an empty list when there are none",
    )


class ProblemDraft(BaseModel):
    """One problem as produced by the critic prompt (no chunk stamp yet)."""

    kind: Literal[
        "faithfulness", "terminology", "number", "reference", "style",
        "structure", "language", "other",
    ] = "other"
    severity: Literal["minor", "major"] = "major"
    quote: str = Field(default="", description="Exact offending span from the translation")
    explanation: str = ""
    suggestion: str = ""


class Critique(BaseModel):
    """Response of the critic prompt."""

    problems: list[ProblemDraft] = Field(default_factory=list)


class Problem(ProblemDraft):
    """A problem stamped with the chunk it belongs to (aggregator input)."""

    chunk_id: str = ""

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
    """One chunk of a passage: the unit every batch node actually processes."""

    chunk_id: str                   # "<passage_id>#c<index>"
    passage_id: str
    index: int
    text: str
    translation: str = ""
    context_ref: str = ""
    verses: str = ""
    uncertainties: list[Uncertainty] = field(default_factory=list)  # from the translator

    def as_prompt_dict(self) -> dict:
        return {"text": self.text, "translation": self.translation}


# .prompt frontmatter -> response_model classes (instructor structured output)
RESPONSE_MODELS: dict[str, type[BaseModel]] = {
    "Glossary": Glossary,
    "FoundTerms": FoundTerms,
    "TermDecisions": TermDecisions,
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
