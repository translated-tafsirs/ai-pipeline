# Unified configuration for the QA layer and translation pipeline.
# Supports QAConfig directly (env/defaults), TOML config files via load_config(),
# and LiteLLM's native YAML Router + Dotprompt config via load_litellm_router().

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _env(name: str, default: Any) -> Any:
    value = os.getenv(name)
    return default if value in (None, "") else value


def _resolve_relative_path(raw: str | None, base_dir: Path) -> str | None:
    if not raw:
        return raw
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str(base_dir / p)


def _resolve_env_refs(obj: Any) -> Any:
    """Resolve LiteLLM YAML `os.environ/VAR_NAME` references recursively."""
    if isinstance(obj, str) and obj.startswith("os.environ/"):
        var_name = obj[len("os.environ/"):]
        return os.environ.get(var_name)
    if isinstance(obj, dict):
        return {k: _resolve_env_refs(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env_refs(v) for v in obj]
    return obj


def _configure_prompt_directory(prompt_dir: str | Path) -> None:
    import litellm
    from litellm.integrations.dotprompt import set_global_prompt_directory

    resolved = str(Path(prompt_dir).resolve())
    litellm.global_prompt_directory = resolved
    set_global_prompt_directory(resolved)


def load_litellm_router(config_path: str | Path = "litellm_config.yaml") -> Any:
    """Load a LiteLLM YAML config file into an in-process `litellm.Router`.

    Supports LiteLLM's `model_list`, `router_settings` (rpm/tpm, routing_strategy,
    num_retries, timeout, cooldown_time, allowed_fails, fallbacks),
    `litellm_settings.global_prompt_directory`, and `os.environ/VAR_NAME` keys.
    """
    import yaml
    from litellm import Router

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict) or "model_list" not in raw:
        raise ValueError(f"Expected a LiteLLM YAML config with a 'model_list' key in {path}.")

    litellm_settings = raw.get("litellm_settings") or {}
    prompt_dir = litellm_settings.get("global_prompt_directory")
    if prompt_dir:
        resolved_dir = _resolve_relative_path(str(prompt_dir), path.resolve().parent)
        if resolved_dir:
            _configure_prompt_directory(resolved_dir)

    model_list = _resolve_env_refs(raw["model_list"])
    router_settings = _resolve_env_refs(raw.get("router_settings") or {})
    return Router(model_list=model_list, **router_settings)


@dataclass
class LiteLLMConfig:
    """Points to LiteLLM's native YAML Router + Dotprompt config."""

    config_path: str = "litellm_config.yaml"

    def build_router(self) -> Any:
        return load_litellm_router(self.config_path)


@dataclass
class TranslatorConfig:
    model: str = "translator-default"
    prompt_id: str = "translator"
    prompt_dir: str = "prompts"
    source_profile: str = "profiles/source/classical_arabic.md"
    target_profile: str = "profiles/target/turkish.md"
    target_language: str = "tr"


@dataclass
class PathsConfig:
    quran_script_json: str | None = None
    tafsir_json: str | None = None
    source_tafsir_name: str | None = None
    target_tafsir_name: str | None = None
    checkpoint_path: str | None = None
    output_json: str | None = None


@dataclass
class QAConfig:
    backtranslator_model: str = field(
        default_factory=lambda: _env("BACKTRANSLATOR_MODEL", "qa-backtranslator")
    )

    embedding_backend: str = field(
        default_factory=lambda: _env("QA_EMBEDDING_BACKEND", "sentence_transformers")
    )
    embedding_model: str = field(
        default_factory=lambda: _env(
            "QA_EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
    )

    # Optional LiteLLM YAML config path for Router-based backtranslation / embeddings
    litellm_config_path: str | None = field(
        default_factory=lambda: _env("LITELLM_CONFIG_PATH", None)
    )

    temperature: float = 0.0  # level of determination vs variation
    timeout: int = 120
    max_retries: int = 3

    min_embedding_similarity: float = 0.75
    min_fuzzy_similarity: float = 40.0

    min_arabic_words_for_ratio: int = 6
    length_ratio_warn: tuple[float, float] = (0.9, 3.0)
    length_ratio_error: tuple[float, float] = (0.45, 4.5)

    critical_codes: tuple[str, ...] = (
        "empty_translation",
        "malformed_output",
        "wrong_language",
        "quran_quote_altered",
        "quran_quote_missing",
        "critical_glossary_violation",
    )

    high_codes: tuple[str, ...] = (
        "number_mismatch",
        "name_mismatch",
        "reference_mismatch",
        "possible_negation_loss",
        "possible_condition_loss",
        "possible_modality_change",
        "possible_omission",
        "possible_addition",
        "glossary_violation",
    )

    def build_router(self) -> Any:
        if not self.litellm_config_path:
            return None
        return load_litellm_router(self.litellm_config_path)

    @classmethod
    def from_toml(cls, config_path: str | Path = "config.toml") -> QAConfig:
        return load_config(config_path).qa


@dataclass
class PipelineConfig:
    """Unified root config combining LiteLLM routing, translator, paths, and QA settings."""

    litellm: LiteLLMConfig = field(default_factory=LiteLLMConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    qa: QAConfig = field(default_factory=QAConfig)

    def build_router(self) -> Any:
        return self.litellm.build_router()


def _build_qa_config(raw_qa: dict[str, Any], default_litellm_config: str | None, base_dir: Path) -> QAConfig:
    kwargs: dict[str, Any] = dict(raw_qa)
    for tuple_field in ("length_ratio_warn", "length_ratio_error", "critical_codes", "high_codes"):
        if tuple_field in kwargs and isinstance(kwargs[tuple_field], list):
            kwargs[tuple_field] = tuple(kwargs[tuple_field])
    if "litellm_config_path" in kwargs and kwargs["litellm_config_path"]:
        kwargs["litellm_config_path"] = _resolve_relative_path(
            str(kwargs["litellm_config_path"]), base_dir
        )
    elif default_litellm_config is not None:
        kwargs["litellm_config_path"] = default_litellm_config
    return QAConfig(**kwargs)


def load_config(config_path: str | Path = "config.toml") -> PipelineConfig:
    """Load unified TOML configuration from `config_path` and resolve relative paths."""
    path = Path(config_path)
    with path.open("rb") as f:
        data = tomllib.load(f)

    base_dir = path.resolve().parent

    raw_litellm = dict(data.get("litellm") or {})
    if "config_path" in raw_litellm and raw_litellm["config_path"]:
        raw_litellm["config_path"] = _resolve_relative_path(
            str(raw_litellm["config_path"]), base_dir
        )
    litellm_cfg = LiteLLMConfig(**raw_litellm)

    raw_translator = dict(data.get("translator") or {})
    for field_name in ("prompt_dir", "source_profile", "target_profile"):
        if field_name in raw_translator and raw_translator[field_name]:
            raw_translator[field_name] = _resolve_relative_path(
                str(raw_translator[field_name]), base_dir
            )
    translator_cfg = TranslatorConfig(**raw_translator)

    raw_paths = dict(data.get("paths") or {})
    for field_name in ("quran_script_json", "tafsir_json", "checkpoint_path", "output_json"):
        if field_name in raw_paths and raw_paths[field_name]:
            raw_paths[field_name] = _resolve_relative_path(
                str(raw_paths[field_name]), base_dir
            )
    paths_cfg = PathsConfig(**raw_paths)

    default_litellm_path = litellm_cfg.config_path if "litellm" in data else None
    qa_cfg = _build_qa_config(dict(data.get("qa") or {}), default_litellm_path, base_dir)

    return PipelineConfig(
        litellm=litellm_cfg,
        translator=translator_cfg,
        paths=paths_cfg,
        qa=qa_cfg,
    )
