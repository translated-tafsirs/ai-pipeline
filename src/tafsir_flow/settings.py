"""Pipeline configuration, loaded from config/pipeline.yaml.

All relative paths in the YAML are resolved against the project root
(the directory containing config/, prompts/, profiles/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class LoaderConfig(BaseModel):
    tafsir_path: Path
    script_path: Path | None = None
    source_name: str | None = None


class ChunkerConfig(BaseModel):
    engine: Literal["auto", "wtpsplit", "splitter"] = "auto"
    wtpsplit_model: str = "sat-3l"
    chunk_chars: int = Field(default=900, ge=200)
    overlap_sentences: int = Field(default=1, ge=0)


class GlinerConfig(BaseModel):
    source_model: str = "NAMAA-Space/gliner_arabic-v2.1"
    target_model: str = "knowledgator/gliner-x-base-v0.5"
    threshold: float = Field(default=0.4, gt=0.0, lt=1.0)
    max_chars_per_pass: int = Field(default=1200, ge=200)


class TermsConfig(BaseModel):
    max_terms: int = Field(default=60, ge=1)


class ReviewConfig(BaseModel):
    max_iterations: int = Field(default=3, ge=1)


class LLMConfig(BaseModel):
    config_path: Path = Path("config/llm.yaml")
    cache: bool = False
    cache_dir: Path = Path(".llm_cache")


class OutputConfig(BaseModel):
    dir: Path = Path("output")
    translated_source_name: str = "tafsir_translated_en"


class TafsirFlowSettings(BaseModel):
    loader: LoaderConfig
    chunker: ChunkerConfig = ChunkerConfig()
    gliner: GlinerConfig = GlinerConfig()
    terms: TermsConfig = TermsConfig()
    review: ReviewConfig = ReviewConfig()
    llm: LLMConfig = LLMConfig()
    output: OutputConfig = OutputConfig()
    prompts_dir: Path = Path("prompts")
    profiles_dir: Path = Path("profiles")

    @classmethod
    def load(
        cls,
        config_path: str | Path = "config/pipeline.yaml",
        root: str | Path | None = None,
    ) -> TafsirFlowSettings:
        """Load settings from YAML.

        `root` defaults to the parent of the config's directory (i.e. the
        project root when the config lives in <root>/config/pipeline.yaml).
        All relative paths from the YAML are anchored there.
        """
        path = Path(config_path).resolve()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        project_root = Path(root).resolve() if root else path.parent.parent
        settings = cls.model_validate(raw)

        def anchor(p: Path) -> Path:
            return p if p.is_absolute() else project_root / p

        settings.loader.tafsir_path = anchor(settings.loader.tafsir_path)
        if settings.loader.script_path is not None:
            settings.loader.script_path = anchor(settings.loader.script_path)
        settings.llm.config_path = anchor(settings.llm.config_path)
        settings.llm.cache_dir = anchor(settings.llm.cache_dir)
        settings.output.dir = anchor(settings.output.dir)
        settings.prompts_dir = anchor(settings.prompts_dir)
        settings.profiles_dir = anchor(settings.profiles_dir)
        return settings


def load_profile(profiles_dir: str | Path, code: str) -> dict:
    """Load a language profile (profiles/<code>.yaml) as a plain dict.

    Templates access it as `profile.<field>`; Jinja2 resolves dict attribute
    access, so no wrapper class is needed.
    """
    path = Path(profiles_dir) / f"{code}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Language profile not found: {path}")
    profile = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(profile, dict):
        raise ValueError(f"Profile {path} must be a YAML mapping.")
    return profile
