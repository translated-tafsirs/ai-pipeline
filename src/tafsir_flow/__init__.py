"""tafsir-flow: a glossary-first tafsir translation pipeline.

Built on Pocket Flow. One linear pass with a single review cycle::

    load -> chunk -> glossary (find + translate terms)
         -> translate -> critique -> terminology check -> number check
         -> aggregate --fix--> review --recheck--> critique  (loop)
                    --done--> export

Read ``flow.py`` for the graph, ``store.py`` for the data contract and
``nodes/`` for the steps (one file per step, named after it). Everything
else is a library the steps use: ``llm.py`` (models), ``prompts.py``,
``cache.py`` (saved LLM results), ``glossary_file.py``, ``passages.py``,
``markdown.py``, ``chunking.py``, ``arabic.py``. ``README.md`` explains the
whole design.
"""

from tafsir_flow.flow import build_flow, run_pipeline
from tafsir_flow.settings import TafsirFlowSettings, load_profile, load_source_profile

__version__ = "0.5.0"

__all__ = [
    "TafsirFlowSettings",
    "build_flow",
    "load_profile",
    "load_source_profile",
    "run_pipeline",
    "__version__",
]
