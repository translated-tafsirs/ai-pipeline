"""Pydantic schemas shared by prompts, nodes, and the LLM structured-output layer.

`Glossary` / `Critique` / `TafsirTranslation` are the instructor response models
referenced from .prompt frontmatter. `Problem` is the internal, chunk-stamped
record used by the aggregator and reviewer.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """A problem stamped with the chunk it belongs to (aggregator input)."""

    chunk_id: str = ""

    def dedupe_key(self) -> tuple:
        return (self.chunk_id, self.kind, self.quote.strip(), self.explanation.strip())


# ------------------------------------------------------------ store documents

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

    def as_prompt_dict(self) -> dict:
        return {"text": self.text, "translation": self.translation}


# .prompt frontmatter -> response_model classes (instructor structured output)
RESPONSE_MODELS: dict[str, type[BaseModel]] = {
    "Glossary": Glossary,
    "Critique": Critique,
    "TafsirTranslation": TafsirTranslation,
}


def response_model(name: str | None) -> type[BaseModel] | None:
    if name is None:
        return None
    try:
        return RESPONSE_MODELS[name]
    except KeyError:
        raise KeyError(
            f"Unknown response_model '{name}' in prompt frontmatter. "
            f"Known: {sorted(RESPONSE_MODELS)}"
        ) from None
