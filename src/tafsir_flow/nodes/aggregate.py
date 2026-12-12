"""AggregatorNode: merge all problem buckets; decide done vs another round.

This node OWNS the review-loop policy — the only place the iteration cap
lives. The flow's cycle is expressed by its return value:

* ``"fix"``  -> ReviewerNode revises the affected chunks, then the graph
  loops back to the CriticNode for a recheck.
* ``"done"`` -> nothing to fix, or the iteration cap was reached.

ROLE      Merge + dedupe problems, count the round. There is no cap on
          the number of problems: the reviewer works one chunk at a time
          and only sees that chunk's problems.
READS     PROBLEMS (critic/terminology/numbers), ITER, review.max_iterations
WRITES    LAST_PROBLEMS (all problems of this round; after "done" these are
          the problems still open), ITER (incremented when a fix round starts)
"""

from __future__ import annotations

from pocketflow import AsyncNode

from tafsir_flow.schemas import Problem
from tafsir_flow.settings import ReviewConfig
from tafsir_flow.store import Store


class AggregatorNode(AsyncNode):
    def __init__(self, config: ReviewConfig) -> None:
        super().__init__()
        self.config = config

    async def prep_async(self, shared: dict) -> list[Problem]:
        buckets: dict[str, list[Problem]] = shared.get(Store.PROBLEMS, {})
        merged: list[Problem] = []
        seen: set[tuple] = set()
        for bucket in (Store.CRITIC, Store.TERMINOLOGY, Store.NUMBERS, Store.SANITY):
            for problem in buckets.get(bucket, []):
                key = problem.dedupe_key()
                if key not in seen:
                    seen.add(key)
                    merged.append(problem)
        return merged

    async def post_async(self, shared: dict, merged: list[Problem], _) -> str:
        shared[Store.LAST_PROBLEMS] = merged
        rounds = shared.get(Store.ITER, 0)
        # only a major problem is worth a rewrite: minor ones (style notes) are
        # recorded but never send a passage back
        if any(p.severity == "major" for p in merged) and rounds < self.config.max_iterations:
            shared[Store.ITER] = rounds + 1
            return "fix"
        # clean, or problems remain after the last round: they are open and
        # go to the review file
        shared[Store.ITER] = rounds
        return "done"
