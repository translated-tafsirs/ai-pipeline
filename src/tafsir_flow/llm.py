"""Language models: the real service and an offline stand-in.

* ``LLMService`` — a LiteLLM ``Router`` built from config/llm.yaml. Prompts
  name LOGICAL models ("translator", "critic"); the router maps them to
  concrete providers and applies fallbacks/retries. Structured outputs go
  through instructor, so a response is always a validated pydantic object
  (schemas.py).
* ``EchoLLM`` (``--dry-run``) — no network, no keys. The translator
  "translates" by passing the Arabic through, the critic finds nothing, the
  glossary finds no terms, the reviewer keeps the translation. It runs the
  whole graph offline; it does NOT exercise instructor parsing or real
  critique quality. Tests subclass it to script specific answers.

Both offer the same interface: ``echo``, ``model_id``, ``structured`` and
``complete``.
"""

from __future__ import annotations

import re
from typing import TypeVar

from pydantic import BaseModel

from tafsir_flow.prompts import PromptSpec
from tafsir_flow.schemas import TafsirTranslation

T = TypeVar("T", bound=BaseModel)

# How structured answers are requested (``structured_mode`` in llm.yaml):
# "tools": the model fills in a tool call shaped like the response model
#          (instructor's default; best where the provider supports it).
# "json":  the schema is put in the prompt and JSON is parsed from the reply
#          text; works with any model, for providers that reject tool calls.
STRUCTURED_MODES = {"tools": "TOOLS", "json": "MD_JSON"}


class TruncatedResponse(RuntimeError):
    """The model stopped at its output-length limit (``max_tokens``).

    Raised instead of returning the cut-off text, so it is never used as a
    translation and never recorded by the result cache.
    """


class LLMService:
    """The real models, configured by config/llm.yaml."""

    echo = False

    def __init__(self, router_config: dict) -> None:
        import instructor
        import litellm
        from litellm.router import Router  # heavy imports kept lazy

        self._models = {
            entry["model_name"]: str(entry.get("litellm_params", {}).get("model", ""))
            for entry in router_config["model_list"]
        }
        self._router = Router(
            model_list=router_config["model_list"], **router_config.get("router_settings", {})
        )
        for key, value in router_config.get("litellm_settings", {}).items():
            setattr(litellm, key, value)
        # instructor wraps the router's completion and adds response_model
        # validation, with retries when the reply does not fit the schema
        self._mode = structured_modes(router_config.get("structured_mode"), self._models)
        self._structured_clients = {
            mode: instructor.from_litellm(
                self._router.acompletion, mode=instructor.Mode[STRUCTURED_MODES[mode]]
            )
            for mode in set(self._mode.values())
        }

    @classmethod
    def from_config(cls, config_path) -> LLMService:
        import yaml

        return cls(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})

    def model_id(self, logical_name: str) -> str:
        """The concrete model behind a logical name ("translator" ->
        "gemini/..."). Part of every cache key: switching models redoes the
        work, changing timeouts or retries does not."""
        return self._models.get(logical_name, logical_name)

    async def structured(self, spec: PromptSpec, prompt: str, response_model: type[T]) -> T:
        """Rendered prompt in, validated pydantic object out."""
        client = self._structured_clients[self._mode.get(spec.model, "tools")]
        return await client.chat.completions.create(
            model=spec.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=spec.temperature,
            response_model=response_model,
            max_retries=2,
        )

    async def complete(self, spec: PromptSpec, prompt: str) -> str:
        """Plain text reply (the reviewer returns free text)."""
        response = await self._router.acompletion(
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


def structured_modes(setting, logical_names) -> dict[str, str]:
    """logical model name -> "tools" | "json".

    ``setting`` is llm.yaml's ``structured_mode``: absent (all "tools"), one
    mode for every model, or a mapping with an optional ``default`` key.
    """
    if setting is None:
        setting = {}
    if isinstance(setting, str):
        setting = {"default": setting}
    default = setting.get("default", "tools")
    modes = {name: setting.get(name, default) for name in logical_names}
    unknown = sorted({m for m in [default, *modes.values()]} - STRUCTURED_MODES.keys())
    if unknown:
        raise ValueError(
            f"structured_mode must be one of {sorted(STRUCTURED_MODES)}, got {unknown}"
        )
    return modes


class EchoLLM:
    """Offline stand-in for ``LLMService``; answers are derived from the prompt."""

    echo = True

    def model_id(self, logical_name: str) -> str:
        return "echo"

    async def structured(self, spec: PromptSpec, prompt: str, response_model: type[T]) -> T:
        if response_model is TafsirTranslation:
            return TafsirTranslation(translation=_tafsir_source(prompt))
        return response_model()  # empty Glossary / Critique: no terms, no problems

    async def complete(self, spec: PromptSpec, prompt: str) -> str:
        """The reviewer keeps the current translation unchanged."""
        match = _TRANSLATION_BLOCK.search(prompt)
        return match.group(1).strip() if match else prompt


# The echo answers read these blocks back out of the rendered prompts
# (translator.prompt and reviewer.prompt).
_TAFSIR_BLOCK = re.compile(r"<tafsir>\n?(.*?)\n?</tafsir>", re.DOTALL)
_TRANSLATION_BLOCK = re.compile(
    r"<current_translation>\n?(.*?)\n?</current_translation>", re.DOTALL
)


def _tafsir_source(prompt: str) -> str:
    """The Arabic text between <tafsir> tags."""
    match = _TAFSIR_BLOCK.search(prompt)
    return match.group(1).strip() if match else prompt
