"""tafsir-flow: a glossary-first tafsir translation pipeline.

Built on Pocket Flow. One linear pass with a single review cycle::

    load -> chunk -> extract terms -> glossary -> snapshot numbers
         -> translate -> critique -> extract target terms
         -> terminology check -> number check
         -> aggregate --fix--> review --recheck--> critique  (loop)
                    --done--> export

Read ``flow.py`` for the graph, ``store.py`` for the data contract,
``services/`` for the LLM/chunking/extraction services, ``nodes/`` for
the steps themselves. ``README.md`` explains the whole design.
"""

from tafsir_flow.flow import build_flow, run_pipeline
from tafsir_flow.settings import TafsirFlowSettings, load_profile

__version__ = "0.2.0"

__all__ = [
    "TafsirFlowSettings",
    "build_flow",
    "load_profile",
    "run_pipeline",
    "__version__",
]
