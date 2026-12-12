"""Per-item work with a concurrency cap and isolated failures.

Every LLM step processes many items (chunks, glossary batches). Two rules:

* At most ``concurrency`` items are in flight at once — firing thousands
  of requests together only produces rate-limit errors.
* One failing item never cancels the others. All items are attempted;
  completed ones are already recorded in the result cache, and the step
  then fails with a summary. Rerunning retries only the failed items.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from loguru import logger

Item = TypeVar("Item")
R = TypeVar("R")


class StepFailed(RuntimeError):
    """Some items of a step failed; the rest are recorded (rerun to retry)."""


async def run_isolated(
    step: str,
    items: list[Item],
    worker: Callable[[Item], Awaitable[R]],
    concurrency: int,
    describe: Callable[[Item], str] = str,
) -> list[R]:
    """Run ``worker`` over ``items``; results in item order, or StepFailed."""
    gate = asyncio.Semaphore(concurrency)

    async def one(item: Item) -> R:
        async with gate:
            return await worker(item)

    results = await asyncio.gather(*(one(i) for i in items), return_exceptions=True)
    failures = [
        (item, r) for item, r in zip(items, results, strict=True) if isinstance(r, Exception)
    ]
    for item, error in failures:
        logger.error("{}: {} failed: {!r}", step, describe(item), error)
    if failures:
        raise StepFailed(
            f"{step}: {len(failures)} of {len(items)} item(s) failed "
            f"(first: {describe(failures[0][0])}: {failures[0][1]!r}). "
            f"The {len(items) - len(failures)} completed item(s) are saved; "
            f"run again to retry the failed ones."
        )
    return list(results)
