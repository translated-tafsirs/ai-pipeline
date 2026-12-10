"""LLM service: LiteLLM Router (config/llm.yaml) + Instructor structured outputs.

- `complete()`   -> plain text completion (reviewer)
- `structured()` -> validated Pydantic object via instructor.from_litellm
                   (translator / critic / glossary prompts)

`echo=True` turns the service into a deterministic offline stub: translations
copy through, critiques come back clean, glossaries come back empty. Used for
--dry-run, wiring tests, and CI (no API keys, no network).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TypeVar

from loguru import logger
from pydantic import BaseModel

from tafsir_flow.suppress import suppress_library_noise

T = TypeVar("T", bound=BaseModel)


class LLMService:
    def __init__(
        self,
        config_path: str | Path | None = None,
        cache: bool = False,
        cache_dir: str | Path | None = None,
        echo: bool = False,
    ):
        self.echo = echo
        self._config_path = Path(config_path) if config_path else None
        self._cache_enabled = cache and not echo
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._router = None
        self._structured_clients: dict[bool, object] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- setup

    def _ensure_router(self):
        if self._router is not None:
            return self._router
        if self.echo:
            return None  # never touched in echo mode
        suppress_library_noise()
        import litellm
        from litellm import Router

        with self._lock:
            if self._router is not None:
                return self._router
            config: dict = {}
            if self._config_path and self._config_path.exists():
                import yaml

                config = yaml.safe_load(self._config_path.read_text(encoding="utf-8")) or {}
            router_kwargs = dict(config.get("router_settings") or {})
            self._router = Router(
                model_list=config.get("model_list") or [],
                **router_kwargs,
            )
            if self._cache_enabled:
                from litellm import Cache

                if self._cache_dir:
                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                litellm.cache = Cache(type="disk", disk_cache_dir=str(self._cache_dir))
                logger.info("LLM disk cache at {}", self._cache_dir)
            logger.info("LiteLLM Router ready ({} model(s))", len(config.get("model_list") or []))
            return self._router

    def _instructor_client(self, is_async: bool):
        """instructor wrapper around the router's completion call, cached per mode."""
        self._ensure_router()
        if self.echo:
            return None
        if is_async in self._structured_clients:
            return self._structured_clients[is_async]
        with self._lock:
            if is_async not in self._structured_clients:
                import instructor

                completion = self._router.acompletion if is_async else self._router.completion
                self._structured_clients[is_async] = instructor.from_litellm(completion)
        return self._structured_clients[is_async]

    # ----------------------------------------------------------------- calls

    async def complete(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.2,
    ) -> str:
        if self.echo:
            return f"[echo:{model}] {messages[-1]['content'][:80]}..."
        router = self._ensure_router()
        response = await router.acompletion(
            model=model, messages=messages, temperature=temperature
        )
        return response["choices"][0]["message"]["content"]

    async def structured(
        self,
        model: str,
        messages: list[dict],
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        if self.echo:
            return self._echo_response(model, response_model)
        client = self._instructor_client(is_async=True)
        return await client.chat.completions.create(
            model=model,
            messages=messages,
            response_model=response_model,
            temperature=temperature,
        )

    @staticmethod
    def _echo_response(model: str, response_model: type[T]) -> T:
        """Deterministic structured response: empty glossary, clean critique,
        empty translation wrapper (the Translator node special-cases echo)."""
        logger.debug("Echo LLM response for {} ({})", model, response_model.__name__)
        return response_model()
