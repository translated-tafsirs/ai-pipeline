"""LLM access: one service."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import litellm
import yaml
from dotpromptz import DataArgument, Dotprompt
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMService:
    """Everything the pipeline needs from a language model, in one place."""

    def __init__(self, *, router_config: dict) -> None:
        import instructor
        from litellm.router import Router

        cfg = dict(router_config)

        for key, value in cfg.get("litellm_settings", {}).items():
            setattr(litellm, key, value)

        self._router = Router(
            model_list=cfg["model_list"],
            **cfg.get("router_settings", {}),
        )

        self._structured_client = instructor.from_litellm(
            self._router.acompletion
        )

        self._dotprompt = Dotprompt()

    @classmethod
    def from_config(cls, config_path: str | Path) -> LLMService:
        raw = yaml.safe_load(
            Path(config_path).read_text(encoding="utf-8")
        ) or {}

        return cls(router_config=raw)

    async def render_prompt(self, prompt_name: str, variables: dict):
        if not litellm.global_prompt_directory:
            raise ValueError("Prompt directory not set")

        source = (
            Path(litellm.global_prompt_directory)
            / f"{prompt_name}.prompt"
        ).read_text(encoding="utf-8")

        prompt_object = await self._dotprompt.render(
            source,
            DataArgument(input=dict(variables)),
        )

        messages = [
            {
                "role": m.role,
                "content": (
                    "".join(
                        getattr(p, "text", str(p))
                        for p in m.content
                    )
                    if isinstance(m.content, list)
                    else m.content
                ),
            }
            for m in prompt_object.messages
        ]

        return prompt_object, messages

    async def structured(
        self,
        prompt_id: str,
        response_model: type[T],
        **variables,
    ) -> T:
        prompt, messages = await self.render_prompt(
            prompt_id, variables
        )
        return await self._structured_client.chat.completions.create(
            response_model=response_model,
            model=prompt.model,
            messages=messages,
            temperature=prompt.raw.get('temperature', None) or 0.0,
            max_retries=2,
        )

    async def complete(self, prompt_id: str, **variables) -> str:
        prompt, messages = await self.render_prompt(
            prompt_id, variables
        )
        response = await self._router.acompletion(
            model=prompt.model,
            messages=messages,
            temperature=prompt.raw.get('temperature', None) or 0.0,
        )

        content = response.choices[0].message.content

        if not isinstance(content, str):
            raise TypeError("Expected a textual LLM response")

        return content
