"""The shared-store contract.

Pocket Flow nodes communicate ONLY through a plain dict called ``shared``.
This module is the single place that documents every key in that dict:
who writes it, who reads it, and what shape the value has.

When you add a new key, add it to the table below and give it a constant
here — that way ``grep Store.CHUNKS src/`` finds every reader and writer.

==== store layout ==========================================================
KEY                    WRITER(S)           SHAPE
---------------------  ------------------  --------------------------------
COLLECTION             loader              qul_tafsir.AyahCollection
SOURCE_NAME            loader              str  (QUL tafsir source id)
PASSAGES               loader              list[Passage]
CHUNKS                 chunker             list[Chunk]
CHUNKS_BY_ID           chunker             dict[str, Chunk]
SOURCE_TERMS           TermNode("source")  dict[chunk_id, list[str]]   (Arabic)
TARGET_TERMS           TermNode("target")  dict[chunk_id, list[str]]   (translation)
GLOSSARY               TermTranslatorNode  dict[str, str]  arabic -> translation
SOURCE_NUMBERS         NumberSourceNode    dict[chunk_id, NumberFacts]
PROBLEMS               critic / checks     dict[bucket, list[Problem]]
                                           buckets: "critic" | "terminology" | "numbers"
ITER                   aggregator          int  (completed review rounds)
LAST_PROBLEMS          aggregator          list[Problem] (merged, capped)
ITERATION_PROBLEMS     aggregator          list[dict] (overflow beyond cap)
RUN_REPORT             exporter            dict (counts, iterations, flags)
============================================================================
"""

from __future__ import annotations


class Store:
    """Namespace of shared-dict keys. Pure strings — no behaviour."""

    # -- loader ----------------------------------------------------------
    COLLECTION = "collection"          # vendored QUL AyahCollection
    SOURCE_NAME = "source_name"        # e.g. "sample_tafsir"
    PASSAGES = "passages"              # list[Passage]

    # -- chunker ----------------------------------------------------------
    CHUNKS = "chunks"                  # list[Chunk]
    CHUNKS_BY_ID = "chunks_by_id"      # dict[chunk_id, Chunk]

    # -- extraction + glossary -------------------------------------------
    SOURCE_TERMS = "source_terms"      # dict[chunk_id, list[str]]
    TARGET_TERMS = "target_terms"      # dict[chunk_id, list[str]]
    GLOSSARY = "glossary"              # dict[str, str]

    # -- number checking ---------------------------------------------------
    SOURCE_NUMBERS = "source_numbers"  # dict[chunk_id, NumberFacts]

    # -- review loop -------------------------------------------------------
    PROBLEMS = "problems"              # dict[bucket, list[Problem]]
    ITER = "iter"                      # review rounds completed
    LAST_PROBLEMS = "last_problems"    # merged problem list this round
    ITERATION_PROBLEMS = "iteration_problems"  # overflow beyond the cap

    # problem buckets inside PROBLEMS (one writer each)
    CRITIC = "critic"
    TERMINOLOGY = "terminology"
    NUMBERS = "numbers"

    # -- reporting ----------------------------------------------------------
    RUN_REPORT = "run_report"
