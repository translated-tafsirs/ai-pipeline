"""AggregatorNode: merge all problem buckets; decide done vs another round.

This node OWNS the review-loop policy — the only place the iteration cap
lives. The flow's cycle is expressed by its return value:

* ``"fix"``  -> ReviewerNode revises the affected chunks, then the graph
  loops back to the CriticNode for a recheck.
* ``"done"`` -> nothing to fix, or the iteration cap was reached.

ROLE      Merge + dedupe problems, enforce the cap, count the round.
READS     PROBLEMS (critic/terminology/numbers), ITER, review.max_iterations
WRITES    LAST_PROBLEMS (capped list), ITERATION_PROBLEMS (overflow),
          ITER (incremented when a fix round starts)
DEGRADED  none — pure logic.
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.schemas import Problem
from tafsir_flow.settings import ReviewConfig
from tafsir_flow.store import Store

_MAX_PROBLEMS = 50  # keep a single review round tractable for the LLM


class AggregatorNode(AsyncNode):
    def __init__(self, config: ReviewConfig) -> None:
        super().__init__()
        self.config = config

    async def prep_async(self, shared: dict) -> list[Problem]:
        buckets: dict[str, list[Problem]] = shared.get(Store.PROBLEMS, {})
        merged: list[Problem] = []
        seen: set[tuple] = set()
        for bucket in (Store.CRITIC, Store.TERMINOLOGY, Store.NUMBERS):
            for problem in buckets.get(bucket, []):
                key = problem.dedupe_key()
                if key not in seen:
                    seen.add(key)
                    merged.append(problem)
        return merged

    async def exec_async(self, merged: list[Problem]) -> list[Problem]:
        return merged[:_MAX_PROBLEMS]

    async def post_async(self, shared: dict, prep_res: list[Problem], capped) -> str:
        overflow = prep_res[len(capped):]
        shared[Store.LAST_PROBLEMS] = capped
        if overflow:
            acc = shared.setdefault(Store.ITERATION_PROBLEMS, [])
            acc.extend(p.model_dump() for p in overflow)
        rounds = shared.get(Store.ITER, 0)
        if not capped:
            shared[Store.ITER] = rounds  # always publish the round count
            return "done"
        if rounds >= self.config.max_iterations:
            # problems remain but we stop; the report marks this honestly
            shared[Store.ITER] = rounds
            return "done"
        shared[Store.ITER] = rounds + 1
        return "fix"
