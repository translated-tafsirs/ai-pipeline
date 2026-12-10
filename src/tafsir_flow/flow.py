"""The pipeline graph — the ONLY module that knows how nodes connect.

If you read just one file to understand the system, read this one.

Graph (single linear pass + one review cycle)::

    SourceLoaderNode            QUL JSON -> passages
      |  "default"
    ChunkerNode                 passages -> LLM-budget chunks (Chonkie)
      |  "default"
    TermNode("source")          GLiNER2 terms on the Arabic
      |  "default"
    TermTranslatorNode          terms -> run-wide glossary (1 LLM call)
      |  "default"
    NumberSourceNode            snapshot source numbers (pure code)
      |  "default"
    TranslatorNode              translate every chunk (LLM, glossary-first)
      |  "default"
    CriticNode                  critique every translated chunk (LLM)
      |  "default"
    TermNode("target")          GLiNER2 terms on the translation
      |  "default"
    TerminologyCheckNode        glossary coverage (pure code)
      |  "default"
    NumbersCheckNode            numbers/refs match source (pure code)
      |  "default"
    AggregatorNode              merge problems; decide:
      |  "fix" --> ReviewerNode -- "recheck" --> CriticNode  (loop)
      |  "done"
    ExporterNode                QUL grouped JSON + run_report.json

Two structural invariants (broken = silent no-ops):

1. Every action string a node returns MUST have a successor registered
   here. PocketFlow only warns about missing successors and quietly ends.
2. The loop's stopping rule lives ONLY in AggregatorNode (max_iterations).
   The Reviewer always returns "recheck"; the aggregator decides.
"""

from __future__ import annotations

from pocketflow import AsyncFlow

from tafsir_flow.nodes.aggregate import AggregatorNode
from tafsir_flow.nodes.checks import NumbersCheckNode, TerminologyCheckNode
from tafsir_flow.nodes.chunker_node import ChunkerNode
from tafsir_flow.nodes.critic import CriticNode
from tafsir_flow.nodes.export import ExporterNode
from tafsir_flow.nodes.glossary import TermTranslatorNode
from tafsir_flow.nodes.loader import SourceLoaderNode
from tafsir_flow.nodes.numbers_node import NumberSourceNode
from tafsir_flow.nodes.review import ReviewerNode
from tafsir_flow.nodes.terms import TermNode
from tafsir_flow.nodes.translate import TranslatorNode
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.settings import TafsirFlowSettings


def build_flow(
    settings: TafsirFlowSettings,
    llm: LLMService,
    prompts: PromptLibrary,
    profile: dict,
) -> AsyncFlow:
    """Wire every node. Services are constructed here and injected."""
    loader = SourceLoaderNode(settings)
    chunker = ChunkerNode(settings)
    term_source = TermNode(
        "source",
        repo=settings.extraction.model,
        threshold=settings.extraction.threshold,
    )
    glossary = TermTranslatorNode(llm, prompts, profile, settings.extraction)
    numbers_source = NumberSourceNode()
    translator = TranslatorNode(llm, prompts, profile)
    critic = CriticNode(llm, prompts, profile)
    term_target = TermNode(
        "target",
        repo=settings.target_extraction_model,
        threshold=settings.extraction.threshold,
    )
    check_terms = TerminologyCheckNode()
    check_numbers = NumbersCheckNode()
    aggregator = AggregatorNode(settings.review)
    reviewer = ReviewerNode(llm, prompts, profile)
    exporter = ExporterNode(settings, llm_echo=llm.echo)

    loader - "default" >> chunker
    chunker - "default" >> term_source
    term_source - "default" >> glossary
    glossary - "default" >> numbers_source
    numbers_source - "default" >> translator
    translator - "default" >> critic
    critic - "default" >> term_target
    term_target - "default" >> check_terms
    check_terms - "default" >> check_numbers
    check_numbers - "default" >> aggregator
    aggregator - "fix" >> reviewer
    reviewer - "recheck" >> critic
    aggregator - "done" >> exporter

    return AsyncFlow(start=loader)


async def run_pipeline(
    settings: TafsirFlowSettings,
    llm: LLMService,
    prompts: PromptLibrary,
    profile: dict,
    shared: dict | None = None,
) -> dict:
    """Run the whole pipeline and return the shared store (the run report
    ends up in ``shared["run_report"]``)."""
    flow = build_flow(settings, llm, prompts, profile)
    shared = {} if shared is None else shared
    await flow.run_async(shared)
    return shared
