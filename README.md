# tafsir-flow

A **glossary-first translation pipeline** for classical tafsir, built on
Pocket Flow (vendored — the graph engine is one readable file in this repo).
It takes QUL tafsir JSON in, produces a translated QUL JSON out — with a
run-wide term glossary, deterministic number/terminology verification, an
agentic review loop, and **checkpoint/resume**: an interrupted run continues
where it stopped and never repeats completed paid work.

```
load → chunk → extract terms → build glossary → snapshot numbers
     → translate → critique → extract target terms
     → terminology check → number check
     → aggregate ──fix──▶ review ──recheck──▶ critique   (loop, capped)
                └──done──▶ export (QUL grouped JSON + run report)
```

---

## 1. How to read this codebase

There are three layers, and they only meet in `flow.py`:

| Layer | Where | Knows about | Never touches |
|---|---|---|---|
| **Services** | `src/tafsir_flow/services/` | the outside world: LLMs, Chonkie, GLiNER2.5, prompt files | the graph engine |
| **Nodes** | `src/tafsir_flow/nodes/` | one step each: read store → work → write store | each other |
| **Graph** | `flow.py` | which node follows which | how nodes work |

Every node file opens with a header documenting its **ROLE / READS / WRITES /
PROMPT / DEGRADED / RESUME** behavior. `store.py` is the contract sheet: every shared
key, who writes it, who reads it. The graph engine itself is
`src/tafsir_flow/_pocketflow.py` — 99 lines, worth reading once.

If you read `flow.py` + `store.py`, you know the whole system's shape; each
node body is then self-explanatory.

## 2. The shared store (the data contract)

Nodes never call each other; they exchange data through one dict (`shared`).
`store.py` defines the keys as constants. The main flow of data:

| Producer | Key | Shape | Consumed by |
|---|---|---|---|
| `SourceLoaderNode` | `passages` | `list[Passage]` | chunker, exporter |
| `ChunkerNode` | `chunks`, `chunks_by_id` | `list[Chunk]` | everything downstream |
| `TermNode("source")` | `source_terms` | `dict[chunk_id, list[str]]` | glossary builder |
| `TermTranslatorNode` | `glossary` | `dict[str, str]` | translator, critic, checks |
| `NumberSourceNode` | `source_numbers` | `dict[chunk_id, NumberFacts]` | number check |
| `TranslatorNode` / `ReviewerNode` | (mutate `chunks_by_id`) | translation per chunk | critic, checks, exporter |
| `CriticNode` | `problems["critic"]` | `list[Problem]` | aggregator |
| `TermNode("target")` | `target_terms` | `dict[chunk_id, list[str]]` | terminology check |
| `TerminologyCheckNode` | `problems["terminology"]` | `list[Problem]` | aggregator |
| `NumbersCheckNode` | `problems["numbers"]` | `list[Problem]` | aggregator |
| `AggregatorNode` | `last_problems`, `iter`, `last_decision` | capped list, round count, routing | reviewer, exporter |
| `ExporterNode` | `run_report` | dict | you |

`Passage` = one unique QUL `TafsirEntry` (a grouped ayah range).
`Chunk` = one LLM-budget piece of a passage, stamped with its verse context
(`context_ref`, `verses`) so every prompt is self-contained.

A handful of keys exist only for checkpointing: the round markers
(`problems_round`, `target_terms_rounds`, `reviewer_round`, `aggregator_round`)
and `resumed`. They are written in the same node `post` that writes the data
they vouch for — a restored store can never pair a new round with old
artifacts. (`target_terms_rounds` is per chunk: extraction must match the
current translation, so each chunk carries the round it was extracted at.)

## 3. Checkpoint / resume (`checkpoint.py`)

The requirement: **if the project is interrupted, it can continue** — and it
continues *per chunk*, not just per step. The design, one paragraph per concern:

* **Save (per step)** — after *every* completed node step, `checkpointed`
  (wired once in `flow.build_flow`) persists the whole store to
  `output/checkpoint/checkpoint.json`, atomically (tmp file + `os.replace`):
  a kill mid-write can never corrupt the previous checkpoint.
* **Save (per item)** — the expensive batch nodes (translator, critic,
  reviewer, term extraction) ALSO append each completed item to a
  write-ahead journal, `output/checkpoint/journal/<step>.jsonl`, the moment
  it finishes (append + flush + fsync, serialized by a lock). A hard kill
  mid-node — Ctrl-C, SIGKILL, closed laptop — loses at most ONE item, never
  the batch. A torn trailing line (kill mid-append) is skipped with a
  warning on replay.
* **Resume** — on start, `run_pipeline` loads the checkpoint (when present),
  replays the journals into the store (`checkpoint.replay_into`), and then
  nodes short-circuit in their `prep`: one-shot steps check plain presence
  (`GLOSSARY in shared`); steps that run every review round compare their
  round marker against `iter`; journaled steps filter per chunk, so an
  already-translated chunk is never sent to the LLM again. Journal entries
  are round-tagged, so a replay can never resurrect a previous round's
  artifacts.
* **Safety** — the checkpoint carries a SHA-256 fingerprint of the resolved
  settings + language profile. If the configuration changed, resuming would
  silently mix old and new state, so `load()` raises and points at
  `--fresh`. A corrupt file warns and starts fresh instead. Run the CLI
  with the SAME flags between attempts (`--limit`, `--profile`, `--output`
  all change the fingerprint); `--fresh` discards everything,
  `--no-checkpoint` disables saving entirely.
* **Special case** — the vendored QUL `AyahCollection` is deliberately not
  serialized; on resume the loader re-reads it from disk (a plain JSON read)
  and re-attaches it. The QUL utility stays a black box.
* **Honest granularity** — expensive steps are per-item (see above); the
  cheap deterministic ones (load, chunk, glossary, number snapshot, checks,
  aggregate, export) are per-step: they are pure code or a single LLM call,
  so redoing one costs seconds. One detail is load-bearing and tested:
  `StoreCodec.decode` rebuilds `chunks_by_id` FROM the `chunks` list so the
  restored store shares one object per chunk — without that, a journal
  replay would mutate one copy while nodes read the other.

CLI flags: resuming is the DEFAULT. `--fresh` discards the checkpoint;
`--no-checkpoint` disables saving entirely. The run report records
`"resumed": true` when a run was restored.

## 4. The design decisions that matter

**Chonkie for chunking.** `services/chunking.py` wraps Chonkie's
`RecursiveChunker` with Arabic-aware rules (paragraphs → sentences including
`؟` `؛` → clauses → words). Chunks fit a character budget *and* end at
sentence boundaries, so translations stay coherent and the exporter can
re-join them with spaces. A dependency-free `character` engine is the
fallback and keeps tests deterministic.

**One extractor, both sides (GLiNER2.5).** `services/extraction.py` +
`nodes/terms.py`: the SAME node class runs twice — `side="source"` (Arabic,
before translation) proposes glossary terms; `side="target"` (translation,
after critique) feeds the coverage check. The schema is a single `"term"`
label with a tuned description, validated against the real model on
Al-Fatiha tafsir chunks: it returns clean multi-word phrases (`مالك يوم
الدين`, `مصحف القرآن`, `أم الكتاب`) where fine-grained labels (person /
place / book / ...) fragmented the same spans. The adapter flattens the
verified result envelope `{'entities': {'term': [...]}}` and counts
candidates by *normalized* form, so diacritic variants of a term merge
across chunks. Loading the model is lock-protected: parallel `to_thread`
extractions would otherwise race inside `lru_cache` on first use.

**Glossary-first translation.** Terms are extracted and canonically
translated ONCE per run (single LLM call in `TermTranslatorNode`), then the
glossary is injected into translator, critic, and reviewer prompts. This is
what keeps terminology consistent across chunks.

**Deterministic verification.** Numbers (`numbers.py`) and terminology
(`nodes/checks.py`) are checked by pure code, not by an LLM: verse references
as multisets, digits compared by value across Arabic-Indic/Persian/ASCII
orthographies, glossary coverage via normalized substring matching *or* an
extractor-found span. The LLM critic adds judgment (faithfulness, register,
honorifics); these checks add certainty.

**The review loop is owned by one node.** `AggregatorNode` merges and dedupes
all problem buckets, caps the list at 50, increments the round counter, and
returns `"fix"` or `"done"`. `ReviewerNode` always returns `"recheck"`; it
never decides to stop. Three invariants: every action string a node returns
must have a successor registered in `flow.py` (the graph engine only *warns*
about missing ones and quietly ends), the stopping rule lives only in the
aggregator, and the aggregator's decision is checkpointed (`last_decision`)
so a resumed run replays it.

**Degraded modes, stated honestly.** `--dry-run` runs an echo LLM: the
"translation" is the source text, the critic always finds nothing, the
reviewer keeps the text unchanged. That exercises the whole graph, the QUL
round trip, the checkpoint machinery, and the number checks — but NOT
instructor parsing or critique quality; those need real API keys. Same for
GLiNER2.5: degraded ≠ validated.

## 5. Running it

```bash
pip install -e ".[dev]"          # + [ner] for GLiNER2.5 term extraction
cp .env.example .env             # put provider API keys in .env

tafsir-flow --dry-run            # whole graph offline, echo LLM
tafsir-flow --dry-run --limit 3  # first 3 passages only (smoke test)
tafsir-flow --profile en         # real run (models from config/llm.yaml)
tafsir-flow --fresh              # discard a checkpoint, start over
tafsir-flow -v                   # debug logging

python -m tafsir_flow            # same as the tafsir-flow script
pytest -q                        # all tests, fully offline
ruff check src tests
```

Point `loader.tafsir_path` at a real book (`tafsirs/tafsir-*.json`) for a
production run. Outputs land in `output/`: `<translated_source_name>.json`
(QUL grouped JSON, same ayah ranges, verse text carried over),
`run_report.json` (counts, review rounds, problems, glossary size, degraded
flags, `resumed`), and `checkpoint/` (`checkpoint.json` + the per-item
`journal/` — delete the directory or pass `--fresh` to rerun from scratch).

## 6. Configuration

| File | Controls |
|---|---|
| `config/pipeline.yaml` | loader paths, HTML hygiene, chunk budget, GLiNER2.5 model/threshold/glossary cap, loop cap, checkpointing, output |
| `config/llm.yaml` | LiteLLM router: logical names (`translator`, `critic`, `glossary`) → real providers, fallbacks, retries |
| `profiles/<code>.yaml` | target-language style sheet: register, audience, honorifics, transliteration, verse-reference style |
| `prompts/*.prompt` | one file per LLM step: YAML frontmatter (logical model, temperature, `response_model`) + Jinja2 body |

Prompts render with Jinja2 `StrictUndefined`: a missing context variable is a
hard error, never a silently empty prompt. `response_model:` names resolve
against `schemas.py` (`Glossary`, `Critique`, `TafsirTranslation`) — the LLM
literally cannot return the wrong shape.

## 7. Extending it

* **New LLM step** — add `prompts/<name>.prompt`, (optionally) a response
  model in `schemas.py`, a node class in `nodes/`, and two lines in
  `flow.py`.
* **Different chunker/extractor** — both are single-service adapters
  (`services/chunking.py`, `services/extraction.py`); swap the backend
  behind the same small interface.
* **Multi-label schema experiment** — edit the dicts at the top of
  `services/extraction.py`; nothing else changes.
* **New deterministic check** — a node that reads `chunks_by_id` and writes a
  `problems[...]` bucket plus its `problems_round` marker; the aggregator
  picks the bucket up automatically.
* **New store key** — add the constant + doc row in `store.py` AND a codec
  entry in `checkpoint.py`'s table; encoding an unknown key raises, so the
  two files can't drift apart silently.
* **New language** — add `profiles/<code>.yaml`; tune the target-side term
  description in `services/extraction.py`.

## 8. Known limitations (before a real book)

1. **GLiNER2.5 is encouraging but unvalidated at scale.** The Al-Fatiha
   smoke run returned clean, well-bounded phrases (divine epithets, Quran
   names) — better than the out-of-distribution fear. Still: bake off against
   a hand-labeled golden set on richer surahs (names, dates, peoples — e.g.
   Al-Baqarah tafsir) before trusting it, and probe with
   `include_confidence=True` to tune the threshold.
2. **Overlapping terms both enter the glossary** (`القرآن` and
   `مصحف القرآن`) — legitimate as separate entries, but the consistency
   checker enforces both simultaneously.
3. **Word numbers are invisible** ("سبع آيات" vs "seven verses") — only
   digits and verse refs are checked.
4. **Cheap steps resume per step** — the journaled expensive steps
   (translate, critique, review, term extraction) resume per chunk; the
   pure-code steps (load, chunk, glossary, checks, aggregate) still rerun
   wholly if interrupted, which costs seconds, not money.
5. **The recheck re-critiques every chunk**, not only the ones the reviewer
   touched — tripled critic cost per round on long tafsirs.
6. **No concurrency cap or budget guard** — every chunk fires at once; add a
   semaphore and a LiteLLM `max_budget` before large runs.
7. **Glossary is per-run** — no seed-glossary file, no persistence across
   runs of the same project (a checkpointed run does preserve its glossary).

## 9. Vendored code

* `src/tafsir_flow/qul_tafsir.py` — the project's QUL loader, vendored
  byte-identical except a 2-line provenance header. When the upstream copy
  changes, re-vendor manually; it remains the source of truth.
* `src/tafsir_flow/_pocketflow.py` — the Pocket Flow framework (99 lines,
  MIT), vendored so the graph engine is readable and the project has no
  hidden dependency. Both are excluded from linting on purpose.

## 10. Changelog (highlights)

* **0.4.0** — checkpoint/resume: per-step atomic saves, per-item write-ahead
  journal for every expensive step (fsynced appends, torn-line tolerant,
  round-tagged replay), config fingerprint, round-marker skips,
  `--fresh` / `--no-checkpoint`, `resumed` in the report; GLiNER2.5
  `AutoExtractor` + model-load lock; verified result envelope handling
  (`{'entities': {...}}`); diacritic-merged term counting; removed the dead
  legacy modules from the earlier prototype (they were not imported by the
  live graph); Pocket Flow vendored (no external `pocketflow-framework`
  dependency; `markdownify` dropped — it was referenced only in comments).
* **0.2.0** — full rewrite: services/nodes/graph layering, Chonkie
  chunking, GLiNER2 term extraction, glossary-first translation,
  deterministic checks, review loop, QUL round-trip export.
