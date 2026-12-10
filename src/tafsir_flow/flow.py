"""Wire the pipeline graph.

    SourceLoader >> Chunker >> TermExtractor(source) >> TermTranslator
        >> NumberExtractor(source) >> Translator >> Critic
        >> TermExtractor(target) >> NumberExtractor(target) >> Aggregator
    Aggregator - "fix"  >> Reviewer      (affected chunks only)
    Aggregator - "done" >> Exporter
    Reviewer   - "recheck" >> Critic     (the loop; capped by the Aggregator)

All state lives in the shared store; the cycle is bounded by
settings.review.max_iterations.
"""

from __future__ import annotations

from pocketflow import AsyncFlow

from tafsir_flow.nodes import (
    ChunkerNode,
    CriticNode,
    ExporterNode,
    NumberExtractorNode,
    ProblemAggregatorNode,
    ReviewerNode,
    SourceLoaderNode,
    TermExtractorNode,
    TermTranslatorNode,
    TranslatorNode,
)
from tafsir_flow.settings import TafsirFlowSettings


def build_flow(settings: TafsirFlowSettings, llm, prompts, chunker) -> AsyncFlow:
    loader = SourceLoaderNode(settings)
    chunker_node = ChunkerNode(settings, chunker)
    term_source = TermExtractorNode(settings, side="source")
    term_translator = TermTranslatorNode(settings, llm, prompts)
    number_source = NumberExtractorNode(settings, side="source")
    translator = TranslatorNode(settings, llm, prompts)
    critic = CriticNode(settings, llm, prompts)
    term_target = TermExtractorNode(settings, side="target")
    number_target = NumberExtractorNode(settings, side="target")
    aggregator = ProblemAggregatorNode(settings)
    reviewer = ReviewerNode(settings, llm, prompts)
    exporter = ExporterNode(settings)

    loader >> chunker_node >> term_source >> term_translator >> number_source
    number_source >> translator >> critic >> term_target >> number_target >> aggregator
    aggregator - "fix" >> reviewer
    aggregator - "done" >> exporter
    reviewer - "recheck" >> critic

    return AsyncFlow(loader)
