"""LLM access: one service, two modes.

* **real mode** — a LiteLLM ``Router`` built from config/llm.yaml. Prompts
  reference LOGICAL model names ("translator", "critic"); the router maps
  them to concrete providers and applies fallbacks/retries. Structured
  outputs go through instructor, so the response is always a validated
  pydantic object (schemas.py).
* **echo mode** (``--dry-run``) — no network, no keys. Answers are derived
  from the prompt itself: the translator "translates" by passing the Arabic
  source through, the critic finds nothing, the glossary echoes the input
  terms. This exercises the full graph offline; it does NOT exercise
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
_TERM_BULLET = re.compile(r"^\s*-\s+(.+?)\s+\(\d+\s+occurrences?\)\s*$", re.MULTILINE)


class LLMService:
    """Everything the pipeline needs from a language model, in one place."""

    def __init__(self, *, echo: bool = False, router_config: dict | None = None) -> None:
        self.echo = echo
        self._router = None
        self._structured_client = None
        if not echo:
            if router_config is None:
                raise ValueError("Real mode needs router_config (config/llm.yaml)")

            import litellm
            from litellm.router import Router  # heavy import kept lazy

            cfg = dict(router_config)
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
        return response.choices[0].message.content or ""


# ------------------------------------------------------------- echo helpers


def _echo(prompt: str, response_model: type[T]) -> T:
    """Offline answer for a structured prompt, derived from the prompt text."""
    if response_model is TafsirTranslation:
        return TafsirTranslation(translation=_tafsir_source(prompt))
    if response_model is Glossary:
        return _echo_glossary(prompt)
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


def _echo_glossary(prompt: str) -> Glossary:
    """Echo the 'term (N occurrences)' bullets back as identity pairs."""
    from tafsir_flow.schemas import TermPair

    pairs = [TermPair(arabic=term, translation=term) for term in _TERM_BULLET.findall(prompt)]
    return Glossary(terms=pairs)
