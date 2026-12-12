
"""needs_review: translator uncertainties and open problems -> review file."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tafsir_flow.flow import run_pipeline
from tafsir_flow.llm import EchoLLM
from tafsir_flow.nodes.aggregate import AggregatorNode
from tafsir_flow.schemas import Critique, Problem, ProblemDraft, TafsirTranslation, Uncertainty
from tafsir_flow.settings import ReviewConfig
from tafsir_flow.store import Store


def quote_from(prompt: str) -> str:
    """A real span of the translation in a critic prompt (the critic must quote it)."""
    return prompt.split("<translation>", 1)[1].split("</translation>", 1)[0].strip()[:12]


def _review(shared: dict) -> list[dict]:
    path = Path(shared[Store.RUN_REPORT]["review_file"])
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["version"] == 1  # the review server relies on this
    return document["passages"]


class UncertainLLM(EchoLLM):
    """Echo LLM whose translator reports one uncertainty on the first chunk."""

    def __init__(self) -> None:
        super().__init__()
        self.translations = 0

    async def structured(self, spec, prompt, response_model):
        result = await super().structured(spec, prompt, response_model)
        if response_model is TafsirTranslation:
            self.translations += 1
            if self.translations == 1:
                result.uncertainties = [
                    Uncertainty(
                        arabic="قال", rendering="he said", reason="unclear who speaks",
                        alternatives=["Ibn Abbas said"],
                    )
                ]
        return result


class AlwaysCriticalLLM(EchoLLM):
    """Echo LLM whose critic reports the same problem on every chunk, every round."""

    def __init__(self, severity: str) -> None:
        super().__init__()
        self.severity = severity

    async def structured(self, spec, prompt, response_model):
        if response_model is Critique:
            return Critique(
                problems=[
                    ProblemDraft(
                        kind="faithfulness", severity=self.severity,
                        quote=quote_from(prompt), explanation="still wrong",
                    )
                ]
            )
        return await super().structured(spec, prompt, response_model)


def test_clean_run_writes_an_empty_review_file(settings, echo_llm, prompts, profile):
    shared = asyncio.run(run_pipeline(settings, echo_llm, prompts, profile))
    assert _review(shared) == []
    assert shared[Store.RUN_REPORT]["passages_needing_review"] == 0


def test_uncertainty_flags_its_passage(settings, prompts, profile):
    shared = asyncio.run(run_pipeline(settings, UncertainLLM(), prompts, profile))
    review = _review(shared)
    assert len(review) == 1
    (entry,) = review
    assert entry["reasons"] == ["uncertainty"]
    assert entry["uncertainties"][0]["alternatives"] == ["Ibn Abbas said"]
    first = shared[Store.CHUNKS][0]
    assert entry["group_key"] in first.passage_id
    assert shared[Store.RUN_REPORT]["passages_needing_review"] == 1


def test_major_problem_open_after_last_round_flags_every_passage(settings, prompts, profile):
    settings.review.max_iterations = 1
    shared = asyncio.run(run_pipeline(settings, AlwaysCriticalLLM("major"), prompts, profile))
    review = _review(shared)
    assert shared[Store.ITER] == 1
    assert len(review) == len(shared[Store.PASSAGES])
    assert all(e["reasons"] == ["open_major_problem"] for e in review)
    assert all(e["open_problems"][0]["explanation"] == "still wrong" for e in review)
    assert shared[Store.RUN_REPORT]["problems_open"] == len(shared[Store.CHUNKS])


def test_minor_open_problems_alone_do_not_flag(settings, prompts, profile):
    settings.review.max_iterations = 1
    shared = asyncio.run(run_pipeline(settings, AlwaysCriticalLLM("minor"), prompts, profile))
    assert shared[Store.RUN_REPORT]["problems_open"] > 0
    assert _review(shared) == []


def test_minor_problems_never_start_a_rewrite(settings, prompts, profile):
    llm = AlwaysCriticalLLM("minor")
    shared = asyncio.run(run_pipeline(settings, llm, prompts, profile))
    assert shared[Store.ITER] == 0  # recorded, but no fix round
    assert shared[Store.RUN_REPORT]["problems_open"] == len(shared[Store.CHUNKS])


def test_critic_problem_must_quote_the_translation():
    from tafsir_flow.nodes.critique import quotes_translation

    translation = "He said: “Guide us to the Straight Path,” that is, Islam."
    assert quotes_translation('"Guide us to the Straight Path"', translation)
    assert quotes_translation("guide us to the straight path...", translation)
    assert not quotes_translation("", translation)  # a note, not a problem
    assert not quotes_translation("the Right Way", translation)


def test_aggregator_sends_every_problem_to_the_reviewer():
    problems = [
        Problem(chunk_id=f"p#c{i}", kind="style", quote=str(i), explanation="e")
        for i in range(300)
    ]
    shared = {Store.PROBLEMS: {Store.CRITIC: problems}}
    node = AggregatorNode(ReviewConfig(max_iterations=2))
    action = asyncio.run(node.run_async(shared))
    assert action == "fix"
    assert len(shared[Store.LAST_PROBLEMS]) == 300
