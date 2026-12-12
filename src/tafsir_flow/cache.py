"""Checkpoint / resume: every LLM result is recorded under the hash of its inputs.

WHY
    A real tafsir run is hours of paid LLM calls. An interrupted run must
    continue without paying for them again — and a run with a changed
    setting must redo only what that setting actually affects.

HOW
    Every LLM call goes through ``CachingLLM``. Before calling the model it
    hashes exactly what determines the answer:

    * the step (prompt name) and the response format,
    * the concrete model behind the logical name (config/llm.yaml) and the
      temperature,
    * the fully rendered prompt — which already contains the chunk text,
      the language profile, the relevant glossary entries, the verses, the
      current translation, the problems to fix...

    If a result for that hash is recorded, it is returned and no call is
    made. Otherwise the model is called and the result is appended to
    ``<output>/checkpoint/<step>.jsonl`` (flush + fsync, so it survives a
    hard kill) before it is returned.

    Resuming is therefore just running again: the cheap steps (load,
    chunk, checks, export) are recomputed in seconds, and every LLM call
    whose inputs are unchanged is answered from the cache. The review loop
    replays exactly, because each round's inputs are the previous round's
    (recorded) outputs.

WHAT THIS BUYS
    * Settings that don't change a result never force a redo: output names,
      ``review.max_iterations``, ``--limit`` (the first N passages are
      reused when you raise it), timeouts and retries, ``max_concurrency``,
      the output directory's absolute location...
    * Settings that DO change a result redo only what they touch: editing
      the critic prompt keeps every translation; adding a glossary term
      re-translates only the chunks that contain it.
    * Failures are isolated per item (nodes/_batch.py): one failed chunk
      never discards the others — they are already recorded.

FILE FORMAT (tolerant on purpose)
    One JSON object per record: ``{"v": 1, "key": ..., "step": ...,
    "created": ..., "value": ...}``. The reader decodes a stream of JSON
    values, so the files may be pretty-printed or edited by hand. Damaged
    regions (a torn final write, a bad hand edit) are skipped with a
    warning and their items are simply redone. Values are validated against
    the current response model with defaults, so adding or removing fields
    in schemas.py does not invalidate old records; records that no longer
    validate are redone. When a key appears twice, the LAST record wins.

``--fresh`` ignores everything recorded so far (new results are appended,
and they win on later runs); nothing is ever deleted.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, TypeVar

from loguru import logger
from pydantic import BaseModel, ValidationError

from tafsir_flow.services.prompts import PromptSpec

T = TypeVar("T", bound=BaseModel)

FORMAT_VERSION = 1

_DECODER = json.JSONDecoder()
_NEXT_RECORD = re.compile(r"\n\s*\{")


def read_records(path: Path) -> list[dict]:
    """Every JSON object in ``path``, in file order.

    Accepts one-object-per-line JSONL, pretty-printed objects, or a mix.
    Anything that does not decode is skipped up to the next line that
    starts an object, with a warning — the run then redoes those items.
    """
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    records: list[dict] = []
    damaged = 0
    pos = 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        try:
            value, pos = _DECODER.raw_decode(text, pos)
        except json.JSONDecodeError:
            damaged += 1
            nxt = _NEXT_RECORD.search(text, pos + 1)
            if nxt is None:
                break
            pos = nxt.start() + 1
            continue
        if isinstance(value, dict):
            records.append(value)
        elif isinstance(value, list):  # a hand-written array of records
            records.extend(v for v in value if isinstance(v, dict))
    if damaged:
        logger.warning(
            "Skipped {} damaged region(s) in {} — those items will be redone", damaged, path
        )
    return records


class ResultCache:
    """Append-only per-step record files, loaded lazily into memory."""

    def __init__(self, directory: Path, *, fresh: bool = False) -> None:
        self.directory = directory
        self.fresh = fresh
        self._loaded: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def path(self, step: str) -> Path:
        return self.directory / f"{step}.jsonl"

    def _step(self, step: str) -> dict[str, Any]:
        if step not in self._loaded:
            entries: dict[str, Any] = {}
            if not self.fresh:
                skipped = 0
                for record in read_records(self.path(step)):
                    if record.get("v", 1) > FORMAT_VERSION or "key" not in record:
                        skipped += 1
                        continue
                    entries[record["key"]] = record.get("value")
                if skipped:
                    logger.warning(
                        "Ignored {} record(s) in {} written by a newer format",
                        skipped, self.path(step),
                    )
            self._loaded[step] = entries
        return self._loaded[step]

    def get(self, step: str, key: str) -> Any | None:
        return self._step(step).get(key)

    def put(self, step: str, key: str, value: Any) -> None:
        """Record one result durably (sync; call from a worker thread)."""
        record = {
            "v": FORMAT_VERSION,
            "key": key,
            "step": step,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "value": value,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with open(self.path(step), "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._step(step)[key] = value


def cache_key(*parts: Any) -> str:
    """SHA-256 over the JSON of ``parts`` (stable, order-sensitive)."""
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachingLLM:
    """Wraps an LLM service: answers from the cache when the inputs match.

    Same interface as ``LLMService`` (``structured`` / ``complete`` /
    ``echo``). With ``cache=None`` (``--no-checkpoint``) nothing is read
    or recorded, but calls are still counted for the run report.
    ``key_text`` lets a caller hash something other than the
    rendered prompt — the glossary step uses it to leave the ever-growing
    list of known terms out of the key (see nodes/glossary.py).
    """

    def __init__(self, inner, cache: ResultCache | None) -> None:
        self.inner = inner
        self.cache = cache
        self.calls: Counter[str] = Counter()
        self.hits: Counter[str] = Counter()

    @property
    def echo(self) -> bool:
        return getattr(self.inner, "echo", False)

    def _key(self, spec: PromptSpec, kind: str, text: str) -> str:
        model_id = getattr(self.inner, "model_id", lambda name: name)(spec.model)
        return cache_key(spec.name, kind, model_id, spec.temperature, text)

    async def structured(
        self, spec: PromptSpec, prompt: str, response_model: type[T], *, key_text: str | None = None
    ) -> T:
        key = self._key(spec, response_model.__name__, key_text if key_text is not None else prompt)
        cached = self.cache.get(spec.name, key) if self.cache else None
        if cached is not None:
            try:
                result = response_model.model_validate(cached)
                self.hits[spec.name] += 1
                return result
            except ValidationError:
                logger.debug("Cached {} result no longer validates; redoing", spec.name)
        result = await self.inner.structured(spec, prompt, response_model)
        self.calls[spec.name] += 1
        if self.cache:
            await asyncio.to_thread(self.cache.put, spec.name, key, result.model_dump())
        return result

    async def complete(self, spec: PromptSpec, prompt: str) -> str:
        key = self._key(spec, "text", prompt)
        cached = self.cache.get(spec.name, key) if self.cache else None
        if isinstance(cached, str):
            self.hits[spec.name] += 1
            return cached
        result = await self.inner.complete(spec, prompt)
        self.calls[spec.name] += 1
        if self.cache:
            await asyncio.to_thread(self.cache.put, spec.name, key, result)
        return result

    def stats(self) -> dict[str, dict[str, int]]:
        steps = sorted(set(self.calls) | set(self.hits))
        return {s: {"llm_calls": self.calls[s], "cache_hits": self.hits[s]} for s in steps}
