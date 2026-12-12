"""Checkpoint / resume: an interrupted run continues where it stopped.

WHY
    A real tafsir run is hours of paid LLM calls. Losing all of them to a
    crash, Ctrl-C, or a closed laptop is unacceptable — so the pipeline
    keeps durable state on two levels:

    * **Per step** — after every completed node step the whole store is
      written atomically to ``checkpoint.json`` (tmp file + os.replace).
    * **Per item** — the expensive batch nodes (translator, critic,
      reviewer, term extraction) ALSO append each completed item to a
      small journal file (``journal/<step>.jsonl``) the moment it
      finishes, flush + fsync. A hard kill mid-node therefore loses at
      most ONE item, not the whole step.

    A restarted run restores the store, replays the journals into it, and
    then every node skips the work that is already there — per chunk,
    not per step. This is a classic write-ahead log: journal entries are
    the source of truth for an *in-flight* step; the atomic checkpoint
    supersedes them the moment the step completes (and the journal is
    cleared).

HOW IT WORKS (four small pieces)

1. ``StoreCodec`` — explicit per-key codecs between the shared store
   (dataclasses, pydantic models, dicts) and plain JSON. Every Store key
   is listed in one table; an unknown key raises instead of being
   silently dropped. ``Store.COLLECTION`` (the vendored QUL object) is
   deliberately NOT serialized — it is cheap to rebuild from the source
   JSON, so a resumed run's loader re-reads it from disk.

2. ``CheckpointService`` — owns the files:
   ``checkpoint.json`` (atomic whole-store snapshots, fingerprinted) and
   ``journal/<step>.jsonl`` (append-only per-item logs). The checkpoint
   carries a fingerprint: SHA-256 over the resolved settings and the
   language profile. If the configuration changed, resuming would
   silently mix old and new state — ``load()`` raises and points at
   ``--fresh``. Journal writes are serialized by a lock (parallel
   ``to_thread`` item completions append concurrently) and fsynced, so
   they survive SIGKILL; a torn final line (kill mid-append) is skipped
   with a warning on replay.

3. ``replay_into`` — merges journal entries into the restored store,
   using one small merger per step. Entries are round-tagged where the
   step runs every review round (critic, reviewer, target terms), so
   replaying can never resurrect a previous round's artifacts.

4. ``checkpointed(node_cls, service)`` — subclasses a node so its
   completed ``post`` persists the store atomically and clears that
   step's journal (the journal's job is done — the checkpoint now holds
   the data).

RESUME SKIPS (how nodes decide they are already done)
    The store itself is the truth — there is no separate "completed
    steps" log to drift out of sync. One-shot steps check plain presence
    (``GLOSSARY in shared``); steps that run every review round compare
    round markers (Store.PROBLEMS_ROUND, REVIEWER_ROUND,
    AGGREGATOR_ROUND, TARGET_TERMS_ROUNDS) against ``Store.ITER``; the
    journaled batch nodes additionally filter per chunk — a translation,
    critique, or review that is already in the store is never sent
    again. All markers are written in the same ``post`` that writes the
    data they vouch for, so a restored store can never pair "new round"
    with "old artifacts".

GRANULARITY (stated honestly)
    * Expensive steps (translator, critic, reviewer, term extraction):
      per-item durability via the journal — worst case, ONE item reruns.
    * Cheap deterministic steps (load, chunk, glossary, number snapshot,
      checks, aggregate, export): per-step durability — they are pure
      code or a single LLM call, so redoing one of them costs seconds.

SEE ALSO
    tests/test_checkpoint.py — codec round-trips, atomicity, fingerprint
    mismatch, journal replay, and end-to-end "interrupt then resume"
    tests (including a subprocess ``os._exit`` hard kill) that prove no
    completed item is ever repeated.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from loguru import logger

from tafsir_flow.numbers import NumberFacts
from tafsir_flow.schemas import Chunk, Passage, Problem
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store

FILE_NAME = "checkpoint.json"
JOURNAL_DIR_NAME = "journal"

# journal step names — one jsonl file each; keep in sync with the nodes
# that write them and the mergers registered below
STEP_TRANSLATOR = "translator"
STEP_CRITIC = "critic"
STEP_REVIEWER = "reviewer"
STEP_TERMS_SOURCE = "terms_source"
STEP_TERMS_TARGET = "terms_target"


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
        Store.TARGET_TERMS_ROUNDS: (passthru, passthru),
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
        self._restore_object_identity(shared)
        return shared

    @staticmethod
    def _restore_object_identity(shared: dict) -> None:
        """CHUNKS and CHUNKS_BY_ID must hold the SAME Chunk objects.

        A fresh run builds ``chunks_by_id`` from the ``chunks`` list — one
        object per chunk. A naive JSON decode rebuilds them independently,
        and then a per-item journal replay that mutates ``chunks_by_id``
        is INVISIBLE through ``chunks`` (the translator's prep iterates the
        list) — replayed translations silently vanished. Rebuild the dict
        from the list so identity matches the live store.
        """
        if Store.CHUNKS in shared and Store.CHUNKS_BY_ID in shared:
            shared[Store.CHUNKS_BY_ID] = {c.chunk_id: c for c in shared[Store.CHUNKS]}


# --------------------------------------------------------------------------
# journal mergers: journal entries -> restored store
# --------------------------------------------------------------------------


def _merge_translations(shared: dict, entries: list[dict]) -> int:
    """translator: {key: chunk_id, translation} — runs once, no round."""
    by_id: dict[str, Chunk] = shared[Store.CHUNKS_BY_ID]
    done = 0
    for entry in entries:
        chunk = by_id.get(entry["key"])
        if chunk is None:
            continue
        chunk.translation = entry["translation"]
        done += 1
    return done


def _merge_reviews(shared: dict, entries: list[dict]) -> int:
    """reviewer: {key: chunk_id, round, translation}."""
    by_id: dict[str, Chunk] = shared[Store.CHUNKS_BY_ID]
    current = shared.get(Store.ITER, 0)
    done = 0
    for entry in entries:
        if entry.get("round") != current:
            continue  # a previous round's rewrite — superseded, drop it
        chunk = by_id.get(entry["key"])
        if chunk is None:
            continue
        chunk.translation = entry["translation"]
        chunk.review_round = current
        done += 1
    return done


def _merge_critiques(shared: dict, entries: list[dict]) -> int:
    """critic: {key: chunk_id, round, problems: [Problem dicts]}."""
    current = shared.get(Store.ITER, 0)
    bucket = shared.setdefault(Store.PROBLEMS, {}).setdefault(Store.CRITIC, [])
    done = 0
    for entry in entries:
        if entry.get("round") != current:
            continue
        for problem in entry["problems"]:
            bucket.append(Problem.model_validate(problem))
            done += 1
    return done


def _merge_source_terms(shared: dict, entries: list[dict]) -> int:
    """terms_source: {key: chunk_id, terms} — runs once, no round."""
    terms = shared.setdefault(Store.SOURCE_TERMS, {})
    for entry in entries:
        terms[entry["key"]] = entry["terms"]
    return len(entries)


def _merge_target_terms(shared: dict, entries: list[dict]) -> int:
    """terms_target: {key: chunk_id, round, terms}."""
    current = shared.get(Store.ITER, 0)
    terms = shared.setdefault(Store.TARGET_TERMS, {})
    rounds = shared.setdefault(Store.TARGET_TERMS_ROUNDS, {})
    done = 0
    for entry in entries:
        if entry.get("round") != current:
            continue
        terms[entry["key"]] = entry["terms"]
        rounds[entry["key"]] = current
        done += 1
    return done


# step -> merger; the nodes write with the same names
_JOURNAL_MERGERS: dict[str, Callable[[dict, list[dict]], int]] = {
    STEP_TRANSLATOR: _merge_translations,
    STEP_CRITIC: _merge_critiques,
    STEP_REVIEWER: _merge_reviews,
    STEP_TERMS_SOURCE: _merge_source_terms,
    STEP_TERMS_TARGET: _merge_target_terms,
}


# --------------------------------------------------------------------------
# the service: one atomic checkpoint file + per-item journals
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
    """Owns the checkpoint files: atomic saves, per-item journals, loads."""

    def __init__(self, settings: TafsirFlowSettings, profile: dict) -> None:
        self.path = settings.checkpoint_dir / FILE_NAME
        self.journal_dir = settings.checkpoint_dir / JOURNAL_DIR_NAME
        self._fingerprint = _fingerprint(settings, profile)
        # parallel item completions append to the same journal file
        self._journal_lock = Lock()

    # -- whole-store checkpoint -------------------------------------------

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
        self.clear_all_journals()

    # -- per-item journal (write-ahead log) --------------------------------

    def _journal_path(self, step: str) -> Path:
        return self.journal_dir / f"{step}.jsonl"

    def save_item(self, step: str, key: str, payload: dict) -> None:
        """Record ONE completed item of ``step``. Sync (worker thread).

        Append + flush + fsync: survives SIGKILL. The lock serializes
        concurrent item completions so lines never interleave.
        """
        line = json.dumps({"key": key, **payload}, ensure_ascii=False)
        with self._journal_lock:
            self.journal_dir.mkdir(parents=True, exist_ok=True)
            with open(self._journal_path(step), "a", encoding="utf-8") as journal:
                journal.write(line + "\n")
                journal.flush()
                os.fsync(journal.fileno())

    def load_journal(self, step: str) -> list[dict]:
        """Parsed entries for ``step`` (oldest first). Tolerates a torn
        trailing line: a kill mid-append can leave one unterminated line,
        which is skipped with a warning — everything before it is durable."""
        path = self._journal_path(step)
        if not path.exists():
            return []
        entries: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping torn journal line in {}", path)
        return entries

    def clear_journal(self, step: str) -> None:
        """Step completed — the atomic checkpoint now holds its data."""
        self._journal_path(step).unlink(missing_ok=True)

    def clear_all_journals(self) -> None:
        shutil.rmtree(self.journal_dir, ignore_errors=True)

    def replay_into(self, shared: dict) -> dict[str, int]:
        """Merge journal entries into a freshly-restored store (in place).

        Returns {step: items_merged}. Called once by ``run_pipeline`` right
        after ``load()`` and BEFORE the flow starts, so nodes see journal
        state as ordinary store state and skip those items.
        """
        if Store.CHUNKS_BY_ID not in shared:
            # fresh start with stale journals — nothing to merge into
            if self.journal_dir.exists():
                logger.warning("Discarding stale journals (no checkpoint to merge into)")
                self.clear_all_journals()
            return {}
        merged: dict[str, int] = {}
        for step, merger in _JOURNAL_MERGERS.items():
            entries = self.load_journal(step)
            if not entries:
                continue
            done = 0
            for entry in entries:
                try:
                    done += merger(shared, [entry])
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("Skipping malformed journal entry in {}: {}", step, exc)
            merged[step] = done
            if done:
                logger.info("Replayed {} journal item(s) for '{}'", done, step)
        return merged


# --------------------------------------------------------------------------
# graph wiring: save after every completed node step
# --------------------------------------------------------------------------


def checkpointed(node_cls: type, service: CheckpointService | None) -> type:
    """Subclass ``node_cls`` so every completed ``post`` persists the store.

    ``post`` runs after the node has written its output into ``shared`` —
    the one point where the step is complete and the store is consistent.
    It also clears that node's journal: the atomic checkpoint now holds
    the step's data, so the write-ahead log has done its job. A node
    opts in by setting a class attribute ``journal_step = STEP_*``.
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
            step = getattr(self, "journal_step", None)
            if step:
                await asyncio.to_thread(service.clear_journal, step)
            await asyncio.to_thread(service.save, shared, type(self).__name__)
            return action

    # keep log lines and traces readable ("after CriticNode", not "after Checkpointed")
    Checkpointed.__name__ = node_cls.__name__
    Checkpointed.__qualname__ = node_cls.__qualname__
    return Checkpointed
