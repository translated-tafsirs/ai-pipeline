"""ProblemAggregator: dedupe and cap the problems from critic + terminology
coverage + number verification, then decide: fix (loop back through Reviewer)
or done (export). This node owns the loop cap."""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncNode

from tafsir_flow.schemas import Problem
from tafsir_flow.settings import TafsirFlowSettings

_MAX_PROBLEMS = 50  # keep a single review round tractable


class ProblemAggregatorNode(AsyncNode):
    def __init__(self, settings: TafsirFlowSettings):
        super().__init__()
        self.settings = settings

    async def prep_async(self, shared):
        return shared

    async def exec_async(self, shared):
        bucket = shared.setdefault("problems", {})
        seen: set[tuple] = set()
        merged: list[Problem] = []
        for source in ("critic", "terminology", "numbers"):
            for problem in bucket.get(source) or []:
                key = problem.dedupe_key()
                if key in seen:
                    continue
                seen.add(key)
                merged.append(problem)
        shared["last_problems"] = merged[:_MAX_PROBLEMS]
        shared["iteration_problems"] = shared.get("iteration_problems", []) + [
            [p.model_dump() for p in merged[_MAX_PROBLEMS:]]
        ]

        iteration = shared.get("iter", 0)
        cap = self.settings.review.max_iterations
        if merged and iteration < cap:
            return "fix"
        return "done"

    async def post_async(self, shared, _prep_res, action):
        problems: list[Problem] = shared.get("last_problems") or []
        iteration = shared.get("iter", 0)
        if action == "fix":
            logger.info(
                "Iteration {}: {} problem(s) -> sending affected chunks to Reviewer",
                iteration + 1, len(problems),
            )
        else:
            if problems:
                logger.warning(
                    "Done with {} unresolved problem(s) after {} iteration(s): "
                    "they are listed in the run report.",
                    len(problems), iteration,
                )
            else:
                logger.info("Done: no problems outstanding after {} iteration(s).", iteration)
        return action
