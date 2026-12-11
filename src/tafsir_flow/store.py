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
                                           (NOT checkpointed — rebuilt from
                                           disk on resume; see checkpoint.py)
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
LAST_DECISION          aggregator          str  ("fix" | "done") — replayed on resume
RUN_REPORT             exporter            dict (counts, iterations, flags)

-- checkpoint round markers (written with the data they vouch for; nodes
   compare them against ITER to skip work that a resumed run already did) --
PROBLEMS_ROUND         critic / checks     dict[bucket, int] — ITER when the
                                           bucket was last fully written
TARGET_TERMS_ROUNDS    TermNode("target")  dict[chunk_id, int] — ITER when
                                           that chunk's terms were extracted
REVIEWER_ROUND         reviewer            int — ITER when the revision ran
AGGREGATOR_ROUND       aggregator          int — ITER at decision time
RESUMED                run_pipeline        bool — this run restored a checkpoint

-- per-item write-ahead journal (NOT a store key: lives in
   output/checkpoint/journal/<step>.jsonl, written by the expensive batch
   nodes after EACH completed item, so a hard kill mid-node loses at most
   one item; replayed into the store by checkpoint.replay_into, cleared
   when the node's step completes — see checkpoint.py) --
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
    LAST_DECISION = "last_decision"    # aggregator's routing decision

    # problem buckets inside PROBLEMS (one writer each)
    CRITIC = "critic"
    TERMINOLOGY = "terminology"
    NUMBERS = "numbers"

    # -- checkpoint round markers (see table above) -------------------------
    PROBLEMS_ROUND = "problems_round"
    TARGET_TERMS_ROUNDS = "target_terms_rounds"
    REVIEWER_ROUND = "reviewer_round"
    AGGREGATOR_ROUND = "aggregator_round"
    RESUMED = "resumed"

    # -- reporting ----------------------------------------------------------
    RUN_REPORT = "run_report"
