"""Checkpoint / resume: an interrupted run continues where it stopped.

WHY
    A real tafsir run is hours of paid LLM calls. Losing all of them to a
    crash, Ctrl-C, or a closed laptop is unacceptable — so the pipeline
    treats the shared store as durable state: after EVERY completed node
    step the whole store is written atomically to ``checkpoint.json``, and
    a restarted run restores it and skips every step whose output is
    already there. Worst case, exactly one node step of work is redone.

HOW IT WORKS (three small pieces)

1. ``StoreCodec`` — explicit per-key codecs between the shared store
   (dataclasses, pydantic models, dicts) and plain JSON. There is no
   magic: every Store key is listed in one table, and an unknown key raises
   instead of being silently dropped. ``Store.COLLECTION`` (the vendored
   QUL object) is deliberately NOT serialized — it is cheap to rebuild
   from the source JSON, so a resumed run's loader re-reads it from disk.

2. ``CheckpointService`` — one file (``<output>/checkpoint/checkpoint.json``)
   written ATOMICALLY (tmp file + os.replace, so a kill mid-write can never
   corrupt the previous checkpoint). The file carries a fingerprint: a SHA-256
   over the resolved settings and the language profile. If the configuration
   changed since the checkpoint was written, resuming would silently mix old
   and new state — instead, ``load()`` raises and points at ``--fresh``.

3. ``checkpoint_after(node, service)`` — wraps a node's ``post_async`` so
   the store is saved the moment the node has finished writing its output.
   Pocket Flow routes the graph through node returns, so post is exactly
   the "step completed" event. Nodes stay checkpoint-agnostic; the wiring
   happens once in ``flow.build_flow``.

RESUME SKIPS (how nodes decide they are already done)
    The store itself is the truth — there is no separate "completed steps"
    log to drift out of sync. One-shot steps check plain presence
    (``GLOSSARY in shared``); steps that run every review round compare a
    ROUND MARKER (Store.PROBLEMS_ROUND, REVIEWER_ROUND, AGGREGATOR_ROUND,
    TARGET_TERMS_ROUND) against ``Store.ITER``. All markers are written in
    the same ``post`` that writes the data they vouch for, so a restored
    store can never pair "new round" with "old artifacts".

GRANULARITY (stated honestly)
    Saves happen per NODE, not per LLM call: a node killed mid-execution
    has written nothing, so its whole step reruns on resume. Retries
    (tenacity in services/llm.py) already absorb transient per-call
    failures; this checkpoint covers the case where the process itself
    dies. Per-item durability would need nodes that write to the store
    mid-exec and save per item — a deliberate non-goal while it costs
    clarity.

SEE ALSO
    tests/test_checkpoint.py — codec round-trips, atomicity, fingerprint
    mismatch, and an end-to-end "interrupt then resume" that proves no
    LLM call is ever repeated.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from loguru import logger

from tafsir_flow.numbers import NumberFacts
from tafsir_flow.schemas import Chunk, Passage, Problem
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store

FILE_NAME = "checkpoint.json"


class CheckpointError(RuntimeError):
    """The checkpoint exists but was written under a different configuration."""


# --------------------------------------------------------------------------
# per-key codecs: shared-store value <-> JSON-native value
# --------------------------------------------------------------------------


def _passage_from(data: dict) -> Passage:
    # ayah_keys is a tuple in memory but a list in JSON — rebuild it
    data = {**data, "ayah_keys": tuple(data["ayah_keys"])}
    return Passage(**data)


def _problem_list(values: list[dict]) -> list[Problem]:
    return [Problem.model_validate(item) for item in values]


def _codec_table() -> dict[str, tuple[Callable[[Any], Any], Callable[[Any], Any]]]:
    """Store key -> (encode, decode). Keep in sync with store.py's table."""
    passthru = lambda v: v  # noqa: E731 — JSON-native values need no codec
    problems_out = lambda ps: [p.model_dump() for p in ps]  # noqa: E731
    return {
        # loader (COLLECTION intentionally absent — rebuilt from disk)
        Store.SOURCE_NAME: (passthru, passthru),
        Store.PASSAGES: (
            lambda ps: [asdict(p) for p in ps],
            lambda ds: [_passage_from(d) for d in ds],
        ),
        # chunker
        Store.CHUNKS: (
            lambda cs: [asdict(c) for c in cs],
            lambda ds: [Chunk(**d) for d in ds],
        ),
        Store.CHUNKS_BY_ID: (
            lambda m: {k: asdict(c) for k, c in m.items()},
            lambda m: {k: Chunk(**d) for k, d in m.items()},
        ),
        # extraction + glossary
        Store.SOURCE_TERMS: (passthru, passthru),
        Store.TARGET_TERMS: (passthru, passthru),
        Store.GLOSSARY: (passthru, passthru),
        # numbers
        Store.SOURCE_NUMBERS: (
            lambda m: {k: asdict(v) for k, v in m.items()},
            lambda m: {k: NumberFacts(**v) for k, v in m.items()},
        ),
        # review loop
        Store.PROBLEMS: (
            lambda buckets: {b: problems_out(ps) for b, ps in buckets.items()},
            lambda buckets: {b: _problem_list(ps) for b, ps in buckets.items()},
        ),
        Store.LAST_PROBLEMS: (problems_out, _problem_list),
        Store.ITERATION_PROBLEMS: (passthru, passthru),  # already model_dump dicts
        Store.LAST_DECISION: (passthru, passthru),
        Store.ITER: (passthru, passthru),
        Store.RUN_REPORT: (passthru, passthru),
        # round markers + resume flag
        Store.PROBLEMS_ROUND: (passthru, passthru),
        Store.TARGET_TERMS_ROUND: (passthru, passthru),
        Store.REVIEWER_ROUND: (passthru, passthru),
        Store.AGGREGATOR_ROUND: (passthru, passthru),
        Store.RESUMED: (passthru, passthru),
    }


class StoreCodec:
    """Encode/decode the WHOLE shared dict, key by key, no surprises."""

    def __init__(self) -> None:
        self._codecs = _codec_table()

    def encode(self, shared: dict) -> dict:
        out: dict[str, Any] = {}
        for key, value in shared.items():
            if key == Store.COLLECTION:
                # deliberately not serialized — the loader rebuilds it from
                # disk on resume (see module docstring); dropping is correct
                continue
            if key not in self._codecs:
                raise ValueError(
                    f"Store key '{key}' has no checkpoint codec — "
                    f"add it to checkpoint.py's table (and to store.py's docs)."
                )
            out[key] = self._codecs[key][0](value)
        return out

    def decode(self, data: dict) -> dict:
        shared: dict[str, Any] = {}
        for key, value in data.items():
            if key not in self._codecs:
                raise ValueError(f"Checkpoint holds unknown store key '{key}'")
            shared[key] = self._codecs[key][1](value)
        return shared


# --------------------------------------------------------------------------
# the service: one atomic file + configuration fingerprint
# --------------------------------------------------------------------------


def _fingerprint(settings: TafsirFlowSettings, profile: dict) -> str:
    """SHA-256 over everything that changes what a run would do.

    Includes CLI overrides (``--limit`` lives in settings.loader.limit) and
    the language profile, so a resumed run can never mix artifacts produced
    under a different configuration.
    """
    digest = hashlib.sha256()
    digest.update(settings.model_dump_json().encode("utf-8"))
    digest.update(json.dumps(profile, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


class CheckpointService:
    """Owns checkpoint.json: atomic saves, fingerprinted loads."""

    def __init__(self, settings: TafsirFlowSettings, profile: dict) -> None:
        self.path = settings.checkpoint_dir / FILE_NAME
        self._fingerprint = _fingerprint(settings, profile)

    def save(self, shared: dict, label: str = "") -> None:
        """Write the whole store atomically. Sync (runs in a worker thread)."""
        payload = {
            "meta": {"fingerprint": self._fingerprint},
            "shared": StoreCodec().encode(shared),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: readers see old or new, never partial
        logger.debug("checkpoint saved after {} ({} store keys)", label or "?", len(shared))

    def load(self) -> dict | None:
        """Restored store, or None when there is nothing usable to resume.

        Corrupt/unreadable file -> warn and start fresh (the run must go on).
        Configuration mismatch  -> raise CheckpointError: silently mixing two
        configurations is worse than refusing; --fresh resolves it.
        """
        if not self.path.exists():
            return None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Checkpoint unreadable ({}); starting fresh", exc)
            return None
        if payload.get("meta", {}).get("fingerprint") != self._fingerprint:
            raise CheckpointError(
                f"Checkpoint {self.path} was written with a different configuration "
                f"(settings or profile changed). Re-run with --fresh to discard it."
            )
        return StoreCodec().decode(payload["shared"])

    def discard(self) -> None:
        self.path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# graph wiring: save after every completed node step
# --------------------------------------------------------------------------


def checkpointed(node_cls: type, service: CheckpointService | None) -> type:
    """Subclass ``node_cls`` so every completed ``post`` persists the store.

    ``post`` runs after the node has written its output into ``shared`` —
    the one point where the step is complete and the store is consistent.
    Passing ``service=None`` returns the class unchanged, so graph wiring
    stays a single expression.

    IMPORTANT — why a SUBCLASS and not an instance-method wrapper: the
    PocketFlow orchestrator runs ``copy.copy(node)`` before EVERY step. A
    closure replacing ``node.post_async`` would keep calling the ORIGINAL
    instance's post from every copy — the copy's own state (skip flags,
    per-run fields) would be silently ignored. This exact bug emptied
    restored chunks once: the copy skipped in prep, then the original's
    post, seeing a stale skip flag, wrote empty results over the restored
    store. ``super().post_async(...)`` inside a subclass always resolves
    on the instance that is actually running.
    """
    if service is None:
        return node_cls

    class Checkpointed(node_cls):
        async def post_async(self, shared, prep_res, exec_res) -> str:
            action = await super().post_async(shared, prep_res, exec_res)
            await asyncio.to_thread(service.save, shared, type(self).__name__)
            return action

    # keep log lines and traces readable ("after CriticNode", not "after Checkpointed")
    Checkpointed.__name__ = node_cls.__name__
    Checkpointed.__qualname__ = node_cls.__qualname__
    return Checkpointed
