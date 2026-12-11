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

Three structural invariants (broken = silent no-ops):

1. Every action string a node returns MUST have a successor registered
   here. PocketFlow only warns about missing successors and quietly ends.
2. The loop's stopping rule lives ONLY in AggregatorNode (max_iterations).
   The Reviewer always returns "recheck"; the aggregator decides.
3. Every node is wrapped by ``checkpoint_after``: when a node's ``post``
   finishes writing its output, the whole store is persisted, so an
   interrupted run resumes by skipping every already-complete step.
   Nodes themselves never save — the wiring lives only here.

RESUME SKIPS
    ``run_pipeline`` restores a checkpoint (when present and configuration-
    compatible) before the flow starts; nodes then short-circuit in their
    ``prep`` when their output is already in the store. See checkpoint.py.
"""

from __future__ import annotations

from loguru import logger
from pocketflow import AsyncFlow

from tafsir_flow.checkpoint import CheckpointService, checkpointed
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
from tafsir_flow.store import Store


def build_flow(
    settings: TafsirFlowSettings,
    llm: LLMService,
    prompts: PromptLibrary,
    profile: dict,
    checkpointer: CheckpointService | None = None,
) -> AsyncFlow:
    """Wire every node. Services are constructed here and injected.

    Nodes are constructed through ``checkpointed(...)``: with checkpointing
    on, each node class is subclassed so its completed ``post`` persists
    the store (see checkpoint.py for why it must be a class-level subclass).
    """
    def ckpt(cls):
        return checkpointed(cls, checkpointer)

    loader = ckpt(SourceLoaderNode)(settings)
    chunker = ckpt(ChunkerNode)(settings)
    term_source = ckpt(TermNode)(
        "source",
        repo=settings.extraction.model,
        threshold=settings.extraction.threshold,
        checkpointer=checkpointer,
    )
    glossary = ckpt(TermTranslatorNode)(llm, prompts, profile, settings.extraction)
    numbers_source = ckpt(NumberSourceNode)()
    translator = ckpt(TranslatorNode)(llm, prompts, profile, checkpointer)
    critic = ckpt(CriticNode)(llm, prompts, profile, checkpointer)
    term_target = ckpt(TermNode)(
        "target",
        repo=settings.target_extraction_model,
        threshold=settings.extraction.threshold,
        checkpointer=checkpointer,
    )
    check_terms = ckpt(TerminologyCheckNode)()
    check_numbers = ckpt(NumbersCheckNode)()
    aggregator = ckpt(AggregatorNode)(settings.review)
    reviewer = ckpt(ReviewerNode)(llm, prompts, profile, checkpointer)
    exporter = ckpt(ExporterNode)(settings, llm_echo=llm.echo)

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
) -> dict:
    """Run the whole pipeline and return the shared store (the run report
    ends up in ``shared["run_report"]``).

    Resume: with checkpointing enabled (the default), an existing
    compatible checkpoint is restored first, its per-item journals are
    replayed into the store, and nodes skip the work that is already
    there — per chunk; ``--fresh`` discards everything instead.
    """
    shared: dict = {}
    checkpointer = None
    if settings.checkpoint.enabled:
        checkpointer = CheckpointService(settings, profile)
        if settings.checkpoint.fresh:
            checkpointer.discard()
            logger.info("Checkpoint discarded (--fresh); starting from scratch")
        else:
            restored = checkpointer.load()
            if restored is not None:
                shared = restored
                shared[Store.RESUMED] = True
                replayed = checkpointer.replay_into(shared)
                logger.info(
                    "Resumed from {} — completed steps and items will be skipped "
                    "(journal replay: {})",
                    checkpointer.path,
                    replayed or "nothing in flight",
                )
    flow = build_flow(settings, llm, prompts, profile, checkpointer=checkpointer)
    await flow.run_async(shared)
    return shared
