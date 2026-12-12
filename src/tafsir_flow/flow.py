"""The pipeline graph — the ONLY module that knows how nodes connect.

If you read just one file to understand the system, read this one.

Graph (single linear pass + one review cycle)::

    SourceLoaderNode            QUL JSON -> passages
      |  "default"
    ChunkerNode                 passages -> LLM-budget chunks (Chonkie)
      |  "default"
    GlossaryNode                find + translate terms (LLM, per batch);
      |  "default"              adds new terms to the glossary FILE
    TranslatorNode              translate every chunk (LLM, glossary-first)
      |  "default"
    CriticNode                  critique every translated chunk (LLM)
      |  "default"
    TerminologyCheckNode        glossary coverage (pure code)
      |  "default"
    NumbersCheckNode            numbers/refs match source (pure code)
      |  "default"
    SanityCheckNode             empty, leaked prompt, paragraphs, language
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

RESUME
    Every LLM call goes through ``CachingLLM`` (cache.py), which answers
    from the recorded results when the call's inputs are unchanged. So an
    interrupted run is resumed by simply running it again; nodes contain
    no resume logic at all.
"""

from __future__ import annotations

from pocketflow import AsyncFlow

from tafsir_flow.cache import CachingLLM, ResultCache
from tafsir_flow.nodes.aggregate import AggregatorNode
from tafsir_flow.nodes.check import NumbersCheckNode, SanityCheckNode, TerminologyCheckNode
from tafsir_flow.nodes.chunk import ChunkerNode
from tafsir_flow.nodes.critique import CriticNode
from tafsir_flow.nodes.export import ExporterNode
from tafsir_flow.nodes.glossary import GlossaryNode
from tafsir_flow.nodes.load import SourceLoaderNode
from tafsir_flow.nodes.review import ReviewerNode
from tafsir_flow.nodes.translate import TranslatorNode
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.settings import TafsirFlowSettings, load_source_profile


def build_flow(
    settings: TafsirFlowSettings,
    llm: CachingLLM,
    prompts: PromptLibrary,
    profile: dict,
) -> AsyncFlow:
    """Wire every node. Services are constructed by the caller and injected."""
    concurrency = settings.llm.max_concurrency
    source = load_source_profile(settings.root / "profiles", settings.source_profile)

    loader = SourceLoaderNode(settings)
    chunker = ChunkerNode(settings)
    glossary = GlossaryNode(llm, prompts, profile, source, settings)
    translator = TranslatorNode(llm, prompts, profile, source, concurrency)
    critic = CriticNode(llm, prompts, profile, source, concurrency)
    check_terms = TerminologyCheckNode(
        enabled=not llm.echo, honorifics=profile.get("honorifics") or {}
    )
    check_numbers = NumbersCheckNode()
    check_sanity = SanityCheckNode()
    aggregator = AggregatorNode(settings.review)
    reviewer = ReviewerNode(llm, prompts, profile, source, concurrency)
    exporter = ExporterNode(settings, llm, profile["code"])

    loader - "default" >> chunker
    chunker - "default" >> glossary
    glossary - "default" >> translator
    translator - "default" >> critic
    critic - "default" >> check_terms
    check_terms - "default" >> check_numbers
    check_numbers - "default" >> check_sanity
    check_sanity - "default" >> aggregator
    aggregator - "fix" >> reviewer
    reviewer - "recheck" >> critic
    aggregator - "done" >> exporter

    return AsyncFlow(start=loader)


async def run_pipeline(
    settings: TafsirFlowSettings,
    llm,
    prompts: PromptLibrary,
    profile: dict,
) -> dict:
    """Run the whole pipeline and return the shared store (the run report
    ends up in ``shared["run_report"]``).

    ``llm`` is a plain service (``LLMService`` or a test double); it is
    wrapped in the result cache here, unless checkpointing is disabled.
    """
    cache = (
        ResultCache(settings.checkpoint_dir, fresh=settings.checkpoint.fresh)
        if settings.checkpoint.enabled
        else None
    )
    shared: dict = {}
    flow = build_flow(settings, CachingLLM(llm, cache), prompts, profile)
    await flow.run_async(shared)
    return shared
