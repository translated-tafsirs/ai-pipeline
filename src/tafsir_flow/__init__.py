"""tafsir-flow: a Pocket Flow pipeline for translating tafsir from Arabic.

Public entry points:
    TafsirFlowSettings.load(...)  -- pipeline configuration
    build_flow(...)               -- wire the node graph
    run_pipeline(...)             -- convenience: settings -> flow -> shared store
"""

from tafsir_flow.flow import build_flow
from tafsir_flow.schemas import Chunk, Passage
from tafsir_flow.settings import TafsirFlowSettings

__version__ = "0.1.0"

__all__ = [
    "build_flow",
    "run_pipeline",
    "Chunk",
    "Passage",
    "TafsirFlowSettings",
]


def run_pipeline(settings, llm, prompts, chunker, profile, shared=None):
    """Build the flow and run it synchronously (works from scripts/notebooks)."""
    import asyncio

    flow = build_flow(settings, llm=llm, prompts=prompts, chunker=chunker)
    shared = shared if shared is not None else {"profile": profile, "iter": 0}
    asyncio.run(flow.run_async(shared))
    return shared
