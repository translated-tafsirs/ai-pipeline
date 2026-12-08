"""Translator agent for classical Arabic tafsir built on qul_tafsir.py and LiteLLM.

Uses LiteLLM's in-process Router (configured via litellm_config.yaml for
model routing, rpm/tpm limits, retries, and fallbacks) and LiteLLM's native
Dotprompt integration (`prompt_id` + `prompt_variables`) to render `.prompt` files.

Takes:
- Original Arabic ayat (from AyahCollection or passed directly)
- Original tafsir (TafsirEntry, converted from HTML to Markdown via markdownify)
- An English .prompt file rendered by LiteLLM via prompt_variables
- Source language information (file path or inline text)
- Target language information (file path or inline text)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from markdownify import markdownify as _markdownify
from pydantic import BaseModel, Field
from pydantic import ValidationError

from qul_tafsir import AyahCollection, TafsirEntry

DEFAULT_MODEL = "translator-default"
DEFAULT_CONFIG_PATH = Path("config.toml")
DEFAULT_LITELLM_CONFIG_PATH = Path("litellm_config.yaml")
DEFAULT_PROMPT_ID = "translator"
DEFAULT_PROMPT_DIR = Path("prompts")
DEFAULT_SOURCE_PROFILE = Path("profiles/source/classical_arabic.md")

_LEAKED_MARKERS = (
    "PASSAGE TO TRANSLATE",
    "ORIGINAL AYAT",
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


def html_to_markdown(html: str) -> str:
    """Convert QUL tafsir HTML into clean Markdown using markdownify."""
    if not html:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub("", html)
    converted = _markdownify(
        cleaned,
        heading_style="ATX",
    )
    normalized = converted.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _load_text_or_file(value: str | Path) -> tuple[str, str]:
    """Load text from a file path if it exists (or is a Path), else treat as inline text."""
    if isinstance(value, Path):
        content = value.read_text(encoding="utf-8").strip()
        return content, _short_hash(content)
    candidate = Path(value)
    if "\n" not in value and candidate.exists() and candidate.is_file():
        content = candidate.read_text(encoding="utf-8").strip()
        return content, _short_hash(content)
    content = value.strip()
    return content, _short_hash(content)


def _extract_json_payload(raw: str) -> str:
    """Strip optional markdown code fences around a JSON response."""
    stripped = raw.strip()
    fence_match = _JSON_FENCE_RE.match(stripped)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


class UncertaintyNote(BaseModel):
    arabic_excerpt: str = Field(..., description="Short Arabic phrase that is ambiguous or uncertain")
    translated_excerpt: str = Field(default="", description="How it was rendered in the translation")
    reason: str = Field(..., description="Why the phrase is uncertain")
    candidates: list[str] = Field(default_factory=list, description="Alternative possible renderings")


class TermMapping(BaseModel):
    arabic: str
    target: str
    note: str = ""


class TranslatorOutput(BaseModel):
    translation: str = Field(..., description="Clean Markdown translation of PASSAGE TO TRANSLATE only")
    uncertainties: list[UncertaintyNote] = Field(default_factory=list)
    terms_used: list[TermMapping] = Field(default_factory=list)


class TranslationResult(BaseModel):
    group_key: str
    ayah_keys: tuple[str, ...]
    source_tafsir: str
    target_language: str
    model: str
    prompt_hash: str
    source_profile_hash: str
    target_profile_hash: str
    source_markdown: str
    output: TranslatorOutput
    validation_warnings: list[str] = Field(default_factory=list)
    needs_review: bool = False
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def validate_translation(source_md: str, output: TranslatorOutput) -> list[str]:
    """Run deterministic structural checks on a translated passage."""
    warnings: list[str] = []
    translated = output.translation.strip()

    if not translated:
        warnings.append("Translation is empty.")
        return warnings

    for marker in _LEAKED_MARKERS:
        if marker in translated:
            warnings.append(f"Possible prompt leakage: found {marker!r} in translation.")

    src_len = len(source_md.strip())
    tgt_len = len(translated)
    if src_len >= 100:
        ratio = tgt_len / src_len
        if ratio < 0.15:
            warnings.append(
                f"Translation looks unusually short ({tgt_len} vs {src_len} source chars; possible truncation)."
            )
        elif ratio > 6.0:
            warnings.append(
                f"Translation looks unusually long ({tgt_len} vs {src_len} source chars; possible added commentary)."
            )

    src_paragraphs = [p for p in re.split(r"\n\s*\n", source_md.strip()) if p.strip()]
    tgt_paragraphs = [p for p in re.split(r"\n\s*\n", translated) if p.strip()]
    if len(src_paragraphs) >= 4 and len(tgt_paragraphs) == 1:
        warnings.append(
            f"Paragraph structure collapsed ({len(src_paragraphs)} source paragraphs -> 1 translated paragraph)."
        )

    return warnings


class LiteLLMConfig(BaseModel):
    """Points to LiteLLM's native YAML Router + Dotprompt config."""

    config_path: str = str(DEFAULT_LITELLM_CONFIG_PATH)


class TranslatorConfig(BaseModel):
    model: str = DEFAULT_MODEL
    prompt_id: str = DEFAULT_PROMPT_ID
    prompt_dir: str = str(DEFAULT_PROMPT_DIR)
    source_profile: str = str(DEFAULT_SOURCE_PROFILE)
    target_profile: str
    target_language: str


class PathsConfig(BaseModel):
    quran_script_json: str | None = None
    tafsir_json: str | None = None
    source_tafsir_name: str | None = None
    target_tafsir_name: str | None = None
    checkpoint_path: str | None = None
    output_json: str | None = None


class AppConfig(BaseModel):
    litellm: LiteLLMConfig = Field(default_factory=LiteLLMConfig)
    translator: TranslatorConfig
    paths: PathsConfig = Field(default_factory=PathsConfig)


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


def load_litellm_router(config_path: str | Path = DEFAULT_LITELLM_CONFIG_PATH) -> Any:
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


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load local TOML config from `config_path` and resolve relative file paths."""
    path = Path(config_path)
    with path.open("rb") as f:
        data = tomllib.load(f)

    config = AppConfig.model_validate(data)
    base_dir = path.resolve().parent

    config.litellm.config_path = (
        _resolve_relative_path(config.litellm.config_path, base_dir) or config.litellm.config_path
    )
    config.translator.prompt_dir = (
        _resolve_relative_path(config.translator.prompt_dir, base_dir) or config.translator.prompt_dir
    )
    config.translator.source_profile = (
        _resolve_relative_path(config.translator.source_profile, base_dir)
        or config.translator.source_profile
    )
    config.translator.target_profile = (
        _resolve_relative_path(config.translator.target_profile, base_dir)
        or config.translator.target_profile
    )

    for field_name in ("quran_script_json", "tafsir_json", "checkpoint_path", "output_json"):
        val = getattr(config.paths, field_name)
        if val:
            setattr(config.paths, field_name, _resolve_relative_path(val, base_dir))

    return config


def _is_anthropic_model(model: str, router: Any = None) -> bool:
    lower = model.lower()
    if "claude" in lower or lower.startswith("anthropic/"):
        return True
    if router is not None:
        deployments = (
            router.registry().all()
            if hasattr(router, "registry") and callable(router.registry)
            else getattr(router, "model_list", [])
        )
        for dep in deployments:
            if isinstance(dep, dict):
                dep_name = dep.get("model_name")
                underlying = str(dep.get("litellm_params", {}).get("model", "")).lower()
            else:
                dep_name = getattr(dep, "model_name", None)
                params = getattr(dep, "litellm_params", None)
                underlying = str(
                    params.get("model", "")
                    if isinstance(params, dict)
                    else getattr(params, "model", "")
                ).lower()
            if dep_name == model and ("claude" in underlying or underlying.startswith("anthropic/")):
                return True
    return False


def _default_litellm_call(
    prompt_id: str,
    prompt_variables: dict[str, str],
    model: str,
    *,
    router: Any = None,
) -> str:
    """Call LiteLLM Router (or direct completion) using Dotprompt `prompt_id` + `prompt_variables`."""
    import litellm

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": ""}],
        "prompt_id": prompt_id,
        "prompt_variables": prompt_variables,
        # Enforce the expected response shape instead of merely requesting JSON.
        "response_format": TranslatorOutput,
    }

    if router is not None:
        response = router.completion(**kwargs)
    else:
        response = litellm.completion(**kwargs)

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError(f"Model {model!r} returned an empty response.")
    return content


class TafsirTranslator:
    """Translates QUL TafsirEntry passages via LiteLLM Router + Dotprompt `.prompt` files."""

    def __init__(
        self,
        *,
        target_profile: str | Path,
        target_language: str,
        prompt_id: str = DEFAULT_PROMPT_ID,
        prompt_dir: str | Path = DEFAULT_PROMPT_DIR,
        source_profile: str | Path = DEFAULT_SOURCE_PROFILE,
        model: str = DEFAULT_MODEL,
        router: Any = None,
        litellm_config_path: str | Path | None = DEFAULT_LITELLM_CONFIG_PATH,
        llm_fn: Callable[[dict[str, str]], str] | None = None,
    ) -> None:
        self.prompt_id = prompt_id
        self.prompt_dir = Path(prompt_dir)
        prompt_file = self.prompt_dir / f"{prompt_id}.prompt"
        _, self.prompt_hash = _load_text_or_file(prompt_file)

        self.source_profile, self.source_profile_hash = _load_text_or_file(source_profile)
        self.target_profile, self.target_profile_hash = _load_text_or_file(target_profile)
        self.target_language = target_language
        self.model = model
        self._llm_fn = llm_fn

        if router is not None:
            self.router = router
        elif llm_fn is None and litellm_config_path is not None:
            self.router = load_litellm_router(litellm_config_path)
        else:
            self.router = None

        _configure_prompt_directory(self.prompt_dir)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        **overrides: Any,
    ) -> TafsirTranslator:
        """Construct a TafsirTranslator from config.toml + litellm_config.yaml.

        Any keyword arguments passed in `overrides` (such as `target_language`,
        `target_profile`, `model`, `prompt_id`, `router`, or `llm_fn`) override config values.
        """
        cfg = load_config(config_path)
        params: dict[str, Any] = {
            "prompt_id": cfg.translator.prompt_id,
            "prompt_dir": cfg.translator.prompt_dir,
            "source_profile": cfg.translator.source_profile,
            "target_profile": cfg.translator.target_profile,
            "target_language": cfg.translator.target_language,
            "model": cfg.translator.model,
            "litellm_config_path": cfg.litellm.config_path,
        }
        params.update(overrides)
        return cls(**params)

    def _format_original_ayat(
        self,
        entry: TafsirEntry,
        collection: AyahCollection | None,
        original_ayat: str | None,
    ) -> str:
        if original_ayat is not None:
            return original_ayat.strip() or "(Not provided)"
        if collection is None:
            return "(Not provided)"
        lines: list[str] = []
        for key in entry.ayah_keys:
            if key in collection:
                ayah = collection[key]
                if ayah.text:
                    lines.append(f"[{key}] {ayah.text}")
        return "\n".join(lines) if lines else "(Not provided)"

    def build_prompt_variables(
        self,
        entry: TafsirEntry,
        collection: AyahCollection | None = None,
        *,
        original_ayat: str | None = None,
    ) -> tuple[dict[str, str], str]:
        """Build `prompt_variables` for LiteLLM Dotprompt and return (variables, source_markdown)."""
        source_md = html_to_markdown(entry.text)
        ayat_block = self._format_original_ayat(entry, collection, original_ayat)
        ayat_covered = (
            f"{entry.start_key} - {entry.end_key}" if entry.is_range else entry.start_key
        )
        variables = {
            "source_language_info": self.source_profile,
            "target_language_info": self.target_profile,
            "ayat_covered": ayat_covered,
            "original_ayat": ayat_block,
            "passage_to_translate": source_md,
        }
        return variables, source_md

    def translate_entry(
        self,
        entry: TafsirEntry,
        collection: AyahCollection | None = None,
        *,
        original_ayat: str | None = None,
    ) -> TranslationResult:
        """Translate a single QUL TafsirEntry and run deterministic validation."""
        prompt_variables, source_md = self.build_prompt_variables(
            entry,
            collection=collection,
            original_ayat=original_ayat,
        )

        raw_response = (
            self._llm_fn(prompt_variables)
            if self._llm_fn is not None
            else _default_litellm_call(
                self.prompt_id,
                prompt_variables,
                self.model,
                router=self.router,
            )
        )
        json_text = _extract_json_payload(raw_response)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LiteLLM response for prompt_id={self.prompt_id!r}, model={self.model!r} "
                "was not valid JSON. Check that the configured LiteLLM Dotprompt is "
                "being applied and that the provider returned the requested structured output."
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError(
                f"LiteLLM response for prompt_id={self.prompt_id!r}, model={self.model!r} "
                f"was JSON {type(parsed).__name__}, expected an object with a 'translation' field."
            )

        try:
            output = TranslatorOutput.model_validate(parsed)
        except ValidationError as exc:
            returned_keys = sorted(str(key) for key in parsed.keys())
            raise ValueError(
                f"LiteLLM response for prompt_id={self.prompt_id!r}, model={self.model!r} "
                f"does not match TranslatorOutput. Expected a top-level 'translation' string; "
                f"received JSON keys: {returned_keys}. Check the Dotprompt ID, loaded prompt "
                "directory, and model route."
            ) from exc
        warnings = validate_translation(source_md, output)

        return TranslationResult(
            group_key=entry.group_key,
            ayah_keys=entry.ayah_keys,
            source_tafsir=entry.source,
            target_language=self.target_language,
            model=self.model,
            prompt_hash=self.prompt_hash,
            source_profile_hash=self.source_profile_hash,
            target_profile_hash=self.target_profile_hash,
            source_markdown=source_md,
            output=output,
            validation_warnings=warnings,
            needs_review=bool(output.uncertainties or warnings),
        )

    def _checkpoint_signature(self, group_key: str) -> tuple[str, str, str, str, str]:
        return (
            group_key,
            self.model,
            self.prompt_hash,
            self.source_profile_hash,
            self.target_profile_hash,
        )

    def _load_checkpoints(
        self,
        checkpoint_path: Path,
    ) -> dict[tuple[str, str, str, str, str], TranslationResult]:
        cached: dict[tuple[str, str, str, str, str], TranslationResult] = {}
        if not checkpoint_path.exists():
            return cached
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                res = TranslationResult.model_validate_json(line)
                sig = (
                    res.group_key,
                    res.model,
                    res.prompt_hash,
                    res.source_profile_hash,
                    res.target_profile_hash,
                )
                cached[sig] = res
        return cached

    def translate_collection(
        self,
        collection: AyahCollection,
        source_tafsir: str,
        target_tafsir_name: str,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> list[TranslationResult]:
        """Translate all unique entries for `source_tafsir` in `collection`.

        Attaches each translated passage to `collection` under `target_tafsir_name`
        preserving the exact ayah grouping, and optionally resumes from / appends to
        a JSONL checkpoint file.
        """
        ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
        cached = self._load_checkpoints(ckpt_file) if ckpt_file is not None else {}

        if ckpt_file is not None:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)

        source_entries = collection.unique_tafsir_entries(source_tafsir)
        if not source_entries:
            available_sources = sorted(
                {
                    tafsir_source
                    for ayah in collection
                    for tafsir_source in ayah.tafsirs
                }
            )
            available_text = ", ".join(repr(name) for name in available_sources) or "(none)"
            raise ValueError(
                f"No source tafsir entries found for {source_tafsir!r} in this collection. "
                f"Loaded tafsir source names: {available_text}. "
                "Use one of the loaded names for source_tafsir."
            )

        results: list[TranslationResult] = []
        for entry in source_entries:
            sig = self._checkpoint_signature(entry.group_key)
            if sig in cached:
                result = cached[sig]
            else:
                result = self.translate_entry(entry, collection=collection)
                if ckpt_file is not None:
                    with ckpt_file.open("a", encoding="utf-8") as f:
                        f.write(result.model_dump_json() + "\n")

            collection.add_tafsir(
                target_tafsir_name,
                result.output.translation,
                entry.ayah_keys,
                group_key=entry.group_key,
            )
            results.append(result)

        return results
