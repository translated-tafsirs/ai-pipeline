"""AggregatorNode: merge all problem buckets; decide done vs another round.

This node OWNS the review-loop policy — the only place the iteration cap
lives. The flow's cycle is expressed by its return value:

* ``"fix"``  -> ReviewerNode revises the affected chunks, then the graph
  loops back to the CriticNode for a recheck.
* ``"done"`` -> nothing to fix, or the iteration cap was reached.

ROLE      Merge + dedupe problems, enforce the cap, count the round.
READS     PROBLEMS (critic/terminology/numbers), ITER, review.max_iterations
WRITES    LAST_PROBLEMS (capped list), ITERATION_PROBLEMS (overflow),
          ITER (incremented when a fix round starts),
          LAST_DECISION + AGGREGATOR_ROUND (resume markers)
DEGRADED  none — pure logic.

RESUME    The decision itself is checkpointed (LAST_DECISION +
          AGGREGATOR_ROUND): if a run died right after deciding "fix", the
          resumed aggregator replays "fix" from the store instead of
          re-deriving it, and the loop continues exactly where it was.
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

    async def prep_async(self, shared: dict) -> list[Problem] | None:
        # Resume, crash-after-decision case: the checkpoint holds a decision
        # ("fix") for the round that was about to start (ITER was already
        # incremented, but this round's critique never ran). Replay it —
        # re-merging the stale buckets would re-increment ITER and burn a
        # review round on unchanged problems.
        #
        # NOTE the third clause: a NORMAL loop arrival looks almost identical
        # (AGGREGATOR_ROUND == ITER - 1 there too, because this node decided
        # the previous round) — but then this round's critique HAS run
        # (problems_round["critic"] == iter), and we must re-merge, not skip.
        round_done = shared.get(Store.PROBLEMS_ROUND, {}).get(Store.CRITIC, -1)
        if (
            Store.LAST_PROBLEMS in shared
            and shared.get(Store.AGGREGATOR_ROUND, -1) == shared.get(Store.ITER, 0) - 1
            and round_done != shared.get(Store.ITER, 0)
        ):
            return None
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

    async def exec_async(self, merged: list[Problem] | None) -> list[Problem] | None:
        if merged is None:
            return None
        return merged[:_MAX_PROBLEMS]

    async def post_async(self, shared: dict, prep_res: list[Problem], capped) -> str:
        if capped is None:
            # resume replay: route with the checkpointed decision
            return shared.get(Store.LAST_DECISION, "done")
        overflow = prep_res[len(capped):]
        shared[Store.LAST_PROBLEMS] = capped
        if overflow:
            acc = shared.setdefault(Store.ITERATION_PROBLEMS, [])
            acc.extend(p.model_dump() for p in overflow)
        rounds = shared.get(Store.ITER, 0)
        if not capped:
            decision = "done"
        elif rounds >= self.config.max_iterations:
            # problems remain but we stop; the report marks this honestly
            decision = "done"
        else:
            decision = "fix"
        shared[Store.LAST_DECISION] = decision
        shared[Store.AGGREGATOR_ROUND] = rounds  # the round this decision closes
        if not capped:
            shared[Store.ITER] = rounds  # always publish the round count
        elif decision == "fix":
            shared[Store.ITER] = rounds + 1
        return decision
