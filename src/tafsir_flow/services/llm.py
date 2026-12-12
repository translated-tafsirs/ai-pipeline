"""LLM access: one service, two modes.

* **real mode** — a LiteLLM ``Router`` built from config/llm.yaml. Prompts
  reference LOGICAL model names ("translator", "critic"); the router maps
  them to concrete providers and applies fallbacks/retries. Structured
  outputs go through instructor, so the response is always a validated
  pydantic object (schemas.py).
* **echo mode** (``--dry-run``) — no network, no keys. Answers are derived
  from the prompt itself: the translator "translates" by passing the Arabic
  source through, the critic finds nothing, the glossary finds no terms.
  This exercises the full graph offline; it does NOT exercise
  instructor parsing or real critique quality (see README).
"""

from __future__ import annotations

import re
from typing import TypeVar

from pydantic import BaseModel

from tafsir_flow.schemas import Critique, Glossary, TafsirTranslation

from .prompts import PromptSpec

T = TypeVar("T", bound=BaseModel)

_TAFSIR_BLOCK = re.compile(r"<tafsir>\n?(.*?)\n?</tafsir>", re.DOTALL)
_TRANSLATION_BLOCK = re.compile(
    r"<current_translation>\n?(.*?)\n?</current_translation>", re.DOTALL
)


class TruncatedResponse(RuntimeError):
    """The model stopped at its output-length limit (``max_tokens``).

    Raised instead of returning the cut-off text, so it is never used as a
    translation and never recorded by the result cache.
    """


class LLMService:
    """Everything the pipeline needs from a language model, in one place."""

    def __init__(self, *, echo: bool = False, router_config: dict | None = None) -> None:
        self.echo = echo
        self._router = None
        self._structured_client = None
        self._models: dict[str, str] = {}
        if not echo:
            if router_config is None:
                raise ValueError("Real mode needs router_config (config/llm.yaml)")
            import litellm
            from litellm.router import Router  # heavy import kept lazy

            cfg = dict(router_config)
            self._models = {
                entry["model_name"]: str(entry.get("litellm_params", {}).get("model", ""))
                for entry in cfg["model_list"]
            }
            self._router = Router(
                model_list=cfg["model_list"],
                **cfg.get("router_settings", {}),
            )

            for key, value in cfg.get("litellm_settings", {}).items():
                setattr(litellm, key, value)
            # instructor wraps the router's async completion fn and adds
            # response_model validation + retries on schema violations.
            import instructor

            self._structured_client = instructor.from_litellm(self._router.acompletion)

    @classmethod
    def from_config(cls, config_path, *, echo: bool = False) -> LLMService:
        """Build a real-mode service from config/llm.yaml (or echo mode)."""
        import yaml

        if echo:
            return cls(echo=True)
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return cls(echo=False, router_config=raw)

    # ------------------------------------------------------------------ API

    def model_id(self, logical_name: str) -> str:
        """The concrete model behind a logical name ("translator" ->
        "gemini/..."). Part of every cache key: switching models redoes the
        work, changing timeouts or retries does not."""
        if self.echo:
            return "echo"
        return self._models.get(logical_name, logical_name)

    async def structured(self, spec: PromptSpec, prompt: str, response_model: type[T]) -> T:
        """Rendered prompt in, validated pydantic object out."""
        if self.echo:
            return _echo(prompt, response_model)
        return await self._structured_client.chat.completions.create(  # type: ignore[union-attr]
            model=spec.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=spec.temperature,
            response_model=response_model,
            max_retries=2,
        )

    async def complete(self, spec: PromptSpec, prompt: str) -> str:
        """Plain completion (used by the reviewer, which returns free text)."""
        if self.echo:
            return _echo_text(prompt)
        response = await self._router.acompletion(  # type: ignore[union-attr]
            model=spec.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=spec.temperature,
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise TruncatedResponse(
                f"{spec.name}: reply cut off at the output limit; raise max_tokens for "
                f"'{spec.model}' in config/llm.yaml"
            )
        return choice.message.content or ""


# ------------------------------------------------------------- echo helpers


def _echo(prompt: str, response_model: type[T]) -> T:
    """Offline answer for a structured prompt, derived from the prompt text."""
    if response_model is TafsirTranslation:
        return TafsirTranslation(translation=_tafsir_source(prompt))
    if response_model is Glossary:
        return Glossary()  # dry-run finds no terms
    if response_model is Critique:
        return Critique()  # dry-run assumes a sound translation
    return response_model()


def _echo_text(prompt: str) -> str:
    """Offline reviewer: keep the current translation unchanged."""
    match = _TRANSLATION_BLOCK.search(prompt)
    return match.group(1).strip() if match else prompt


def _tafsir_source(prompt: str) -> str:
    """The Arabic text between <tafsir> tags — echo it as the 'translation'."""
    match = _TAFSIR_BLOCK.search(prompt)
    return match.group(1).strip() if match else prompt
