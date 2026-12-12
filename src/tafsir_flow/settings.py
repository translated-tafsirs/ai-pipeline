"""Typed configuration, loaded from ``config/pipeline.yaml``.

Every knob of the pipeline lives in one nested Pydantic model, so a typo
in a value is a validation error at startup instead of a silent default.
Paths inside the YAML are relative to the project root — the directory
that contains ``config/`` — never to the current working directory.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class LoaderConfig(BaseModel):
    """Where the source text comes from (QUL JSON files)."""

    tafsir_path: Path
    # Optional QUL Quran script JSON; attaches the Arabic verse text of each
    # ayah so every prompt shows what the passage is commenting on.
    script_path: Path | None = None
    # QUL tafsir source id; defaults to the file stem.
    source_name: str | None = None
    # Debug/smoke-test: process only the first N passages (None = all).
    limit: int | None = None


class HygieneConfig(BaseModel):
    """Text clean-up applied before chunking (documents.py)."""

    # QUL entries are HTML (<p>, <div>, <h3>, <span> ...). Turn it into
    # blank-line paragraphs and "### " headings so the LLM translates prose,
    # not markup, and the export keeps the paragraphs. [[...]] footnotes are
    # removed either way.
    strip_html: bool = True


class ChunkerConfig(BaseModel):
    """How a passage is split into LLM-budget chunks (services/chunking.py).

    Chonkie ``RecursiveChunker`` with Arabic-aware sentence rules.
    """

    chunk_chars: int = 900  # one chunk holds at most this many characters
    min_chars: int = 24     # never keep a piece smaller than this


class GlossaryConfig(BaseModel):
    """The persistent glossary (glossary.py, nodes/glossary.py).

    One LLM call per batch of chunks both finds the terms and translates
    them; new terms are added to a JSON file that every run reads first.
    """

    # None -> <output.dir>/glossary/<profile code>.json. "{language}" in a
    # configured path is replaced by the profile code.
    path: Path | None = None
    # one glossary call covers consecutive chunks of a passage up to this size
    batch_chars: int = Field(default=6000, ge=500)


class ReviewConfig(BaseModel):
    """The Critic <-> Reviewer loop cap (nodes/aggregate.py)."""

    max_iterations: int = Field(default=3, ge=1)


class CheckpointConfig(BaseModel):
    """The LLM result cache that makes runs resumable (cache.py)."""

    # Record every LLM result and reuse it when the same inputs come again.
    enabled: bool = True
    # CLI --fresh: ignore results recorded by earlier runs (nothing is deleted).
    fresh: bool = False


class LLMConfig(BaseModel):
    """LiteLLM router config (services/llm.py). Logical names in llm.yaml."""

    config_path: Path = Path("config/llm.yaml")
    # at most this many LLM calls in flight at once (rate limits)
    max_concurrency: int = Field(default=8, ge=1)


class OutputConfig(BaseModel):
    """Where results are written."""

    dir: Path = Path("output")
    # QUL source name of the translation in the exported JSON.
    translated_source_name: str = "sample_tafsir_en"


class TafsirFlowSettings(BaseModel):
    """The whole pipeline configuration."""

    loader: LoaderConfig
    hygiene: HygieneConfig = HygieneConfig()
    chunker: ChunkerConfig = ChunkerConfig()
    glossary: GlossaryConfig = GlossaryConfig()
    review: ReviewConfig = ReviewConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    llm: LLMConfig = LLMConfig()
    output: OutputConfig = OutputConfig()

    # filled by load(): absolute project root, used to resolve relative paths
    root: Path = Path(".")

    @classmethod
    def load(cls, config_path: Path, root: Path | None = None) -> TafsirFlowSettings:
        """Parse pipeline.yaml. ``root`` defaults to the config file's parent dir.

        All file/dir paths in the YAML are then resolved against that root,
        so the CLI works from any working directory.
        """
        config_path = Path(config_path).resolve()
        root = (root or config_path.parent.parent).resolve()
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        settings = cls.model_validate(raw)
        settings.root = root
        settings.loader.tafsir_path = _resolve(settings.loader.tafsir_path, root)
        if settings.loader.script_path:
            settings.loader.script_path = _resolve(settings.loader.script_path, root)
        settings.llm.config_path = _resolve(settings.llm.config_path, root)
        settings.output.dir = _resolve(settings.output.dir, root)
        if settings.glossary.path:
            settings.glossary.path = _resolve(settings.glossary.path, root)
        return settings

    @property
    def checkpoint_dir(self) -> Path:
        """Where the LLM result cache lives — inside the output dir."""
        return self.output.dir / "checkpoint"

    def glossary_path(self, language: str) -> Path:
        """The glossary file for one target language (profile code)."""
        if self.glossary.path is None:
            return self.output.dir / "glossary" / f"{language}.json"
        return Path(str(self.glossary.path).replace("{language}", language))


def _resolve(path: Path, root: Path) -> Path:
    return path if path.is_absolute() else (root / path).resolve()


def load_profile(profiles_dir: Path, code: str) -> dict:
    """Load ``profiles/<code>.yaml`` — the target-language style sheet.

    Injected into every .prompt template as ``profile`` (dot access works
    in Jinja for dict keys: ``profile.register``).
    """
    path = profiles_dir / f"{code}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown profile '{code}' (expected {path})")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "code" not in data:
        raise ValueError(f"Profile {path} must be a mapping with a 'code' key")
    return data
