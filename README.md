# tafsir-flow

A **glossary-first translation pipeline** for classical tafsir, built on
[Pocket Flow](https://github.com/The-Pocket/PocketFlow). It takes QUL tafsir
JSON in and produces a translated QUL JSON out, with a persistent glossary
that grows across runs, deterministic number/terminology verification, an
agentic review loop, and **resumable runs**: every LLM result is recorded,
so an interrupted or re-configured run never pays twice for the same work.

```
load → chunk → glossary (find + translate terms, saved to a file)
     → translate → critique
     → terminology check → number check
     → aggregate ──fix──▶ review ──recheck──▶ critique   (loop, max_iterations rounds)
                └──done──▶ export (QUL grouped JSON + review list + run report)
```

---

## 1. How to read this codebase

There are three layers, and they only meet in `flow.py`:

| Layer | Where | Knows about | Never touches |
|---|---|---|---|
| **Libraries** | `src/tafsir_flow/*.py` | models (`llm.py`), prompts, saved results (`cache.py`), the glossary file, HTML → Markdown, passages, chunking, Arabic text helpers | the graph engine |
| **Nodes** | `src/tafsir_flow/nodes/` | one step each, file named after the step (`load`, `chunk`, `glossary`, `translate`, `critique`, `check`, `aggregate`, `review`, `export`): read store → work → write store | each other |
| **Graph** | `flow.py` | which node follows which | how nodes work |

Every node file opens with a header documenting its **ROLE / READS / WRITES /
PROMPT** (and **DRY RUN**: what it does with the offline `EchoLLM`). `store.py` is the contract sheet: every shared
key, who writes it, who reads it.

If you read `flow.py` + `store.py`, you know the whole system's shape; each
node body is then self-explanatory.

## 2. The shared store (the data contract)

Nodes never call each other; they exchange data through one dict (`shared`).
`store.py` defines the keys as constants. The main flow of data:

| Producer | Key | Shape | Consumed by |
|---|---|---|---|
| `SourceLoaderNode` | `passages` | `list[Passage]` | chunker, exporter |
| `ChunkerNode` | `chunks`, `chunks_by_id` | `list[Chunk]` | everything downstream |
| `GlossaryNode` | `glossary` | `GlossaryFile` | translator, critic, reviewer, terminology check |
| `TranslatorNode` / `ReviewerNode` | (mutate the chunks) | translation per chunk | critic, checks, exporter |
| `CriticNode` | `problems["critic"]` | `list[Problem]` | aggregator |
| `TerminologyCheckNode` | `problems["terminology"]` | `list[Problem]` | aggregator |
| `NumbersCheckNode` | `problems["numbers"]` | `list[Problem]` | aggregator |
| `AggregatorNode` | `last_problems`, `iter` | all problems of the round (open ones after the last), round count | reviewer, exporter |
| `ExporterNode` | `run_report` | dict | you |

`Passage` = one unique QUL `TafsirEntry` (a grouped ayah range).
`Chunk` = one LLM-budget piece of a passage, stamped with its verse context
(`context_ref`, `verses`) so every prompt is self-contained.

The store is never saved; resuming works through the result cache (§4).

## 3. The glossary (`glossary_file.py`, `nodes/glossary.py`)

One LLM call per **batch** of chunks (consecutive chunks of one passage, up
to `glossary.batch_chars`, 10,500 by default) both *finds* the significant
terms and *translates* them (`prompts/glossary.prompt`). Each call is told
which terms in its batch are already in the glossary, so it only returns
new ones.

The glossary is a JSON file, `output/glossary/<language>.json` by default
(`glossary.path`). Every run reads it first, and it is saved — atomically,
pretty-printed, sorted — before translation starts, so the whole run
translates with one complete glossary. Point several tafsirs at the same
file and they share their terminology.

* **Add-only.** The pipeline never changes an existing entry. To fix a
  translation, edit the file; your version is kept and used.
* **To drop a term,** set `"ignore": true` on it. Deleting the entry would
  let the next run add it back.
* Entries are keyed by the normalized Arabic (no diacritics), so variants
  of a term are one entry. When two batches propose the same new term, the
  earlier batch in the text wins, so results don't depend on timing.
* Prompts get only the entries that occur in their chunk, so they stay
  small however large the glossary grows.
* A glossary file that cannot be read is an error; it is never replaced.

## 4. Resuming: the result cache (`cache.py`)

Every LLM call goes through `CachingLLM`. Before calling the model it hashes
exactly what determines the answer: the step, the response format, the
concrete model (from `config/llm.yaml`), the temperature, and the fully
rendered prompt (chunk text, profile, relevant glossary entries, verses,
current translation, problems to fix…). If a result is recorded under that
hash, it is reused; otherwise the model is called and the result appended
to `output/checkpoint/<step>.jsonl` (flush + fsync, so it survives a kill).

Resuming is just running again: the cheap steps (load, chunk, checks,
export) are recomputed in seconds, and every unchanged LLM call is answered
from the cache. What this buys:

* **Settings that don't change a result never force a redo** — the export
  name, `review.max_iterations`, timeouts and retries, `max_concurrency`,
  moving the output folder. Raising `--limit` reuses the first passages.
* **Changes that do affect results redo only what they touch** — editing
  the critic prompt keeps every translation; changing one glossary entry
  re-translates only the chunks that contain that term; switching the
  translator model re-translates everything.
* **The review loop only pays for what changed** — chunks the reviewer did
  not touch are not critiqued again.
* **Failures are isolated** (`nodes/_batch.py`): at most
  `llm.max_concurrency` calls are in flight, one failing item never cancels
  the others, and the step then stops with a summary. Run again to retry
  only the failed items.
* **The files are tolerant.** They may be pretty-printed or edited by hand;
  damaged records are skipped with a warning and redone; records written
  before a schema field was added or removed still load. If a key is
  recorded twice, the later record wins.

`--fresh` ignores everything recorded so far (new results are appended and
win on later runs — nothing is deleted). `--no-checkpoint` records nothing.
The run report's `llm` section shows, per step, how many results came from
the cache and how many calls were actually made.

## 5. The design decisions that matter

**Markdown source, kept paragraphs.** The loader asks each QUL entry for
`to_markdown()`, which runs our markdownify converter (`markdown.py`, a
`MarkdownConverter` subclass). It removes the editors' `[[...]]` footnotes
(manuscript variants, hadith references; about 65k across the QUL tafsirs),
writes paragraphs separated by blank lines, `#` headings and `**bold**`, and
escapes nothing. In as-Saadi an indented line break continues the sentence
and a flush one starts a paragraph. Single brackets such as `[الْحَدِيثِ]`
are the editor's insertions into the text itself, so they stay.

**Chonkie for chunking.** `chunking.py` wraps Chonkie's
`RecursiveChunker` with Arabic-aware rules (paragraphs → sentences including
`؟` `؛` → clauses → words). Chunks fit a character budget *and* end at
paragraph or sentence boundaries. The exporter re-joins them with a blank
line where the source chunk ended a paragraph and with a space otherwise,
so the translation keeps the source's paragraphs.

**Glossary-first translation.** The glossary is complete before the first
chunk is translated, and its relevant entries are injected into the
translator, critic, and reviewer prompts. This is what keeps terminology
consistent across chunks and across books.

**Deterministic verification.** Numbers and terminology
(`nodes/check.py`) are checked by pure code, not by an LLM: verse references
as multisets, digits compared by value across Arabic-Indic/Persian/ASCII
orthographies, glossary coverage via normalized substring matching. The LLM
critic adds judgment (faithfulness, register, honorifics); these checks add
certainty.

**The review loop is owned by one node.** `AggregatorNode` merges and dedupes
all problem buckets, caps the list at 50, increments the round counter, and
returns `"fix"` or `"done"`. `ReviewerNode` always returns `"recheck"`; it
never decides to stop. Every action string a node returns must have a
successor registered in `flow.py` (the graph engine only *warns* about
missing ones and quietly ends).

**Dry run, stated honestly.** `--dry-run` uses `EchoLLM` (`llm.py`): the
"translation" is the source text, the glossary step finds no terms, the
critic always finds nothing, the reviewer keeps the text unchanged. That
exercises the whole graph, the QUL round trip, the cache, and the number
checks — but NOT instructor parsing or output quality; those need real API
keys.

## 6. Running it

```bash
pip install -e ".[dev]"
cp .env.example .env             # put provider API keys in .env

tafsir-flow --dry-run            # whole graph offline, echo LLM
tafsir-flow --dry-run --limit 3  # first 3 passages only (smoke test)
tafsir-flow                      # real run (models from config/llm.yaml)
tafsir-flow --profile en         # target language (default: `profile` in pipeline.yaml)
tafsir-flow --output-name ibn-kathir_en   # name of the translation and its files
tafsir-flow --fresh              # ignore recorded LLM results
tafsir-flow -v                   # debug logging

python -m tafsir_flow            # same as the tafsir-flow script
pytest -q                        # all tests, fully offline
ruff check src tests
```

Point `loader.tafsir_path` at a real book (`tafsirs/tafsir-*.json`) for a
production run. Outputs are named `<source>_<language>` unless
`output.translated_source_name` or `--output-name` says otherwise, and land in
`output/`: `<translated_source_name>.json`
(QUL grouped JSON, same ayah ranges, verse text carried over),
`<translated_source_name>_review.json` (the passages a person should check:
the translator recorded an uncertainty, or a major problem was still open after
the last review round; each with its uncertainties and open problems),
`run_report.json` (counts, review rounds, open problems, passages needing
review, glossary size, LLM calls and cache hits per step), `glossary/<language>.json`, and `checkpoint/`
(the recorded LLM results).

## 7. Configuration

| File | Controls |
|---|---|
| `config/pipeline.yaml` | loader paths, chunk budget, glossary file and batch size, loop cap, checkpointing, LLM concurrency, output |
| `config/llm.yaml` | LiteLLM router: logical names (`translator`, `critic`, `glossary`) → real providers, fallbacks, retries |
| `profiles/<code>.yaml` | target-language style sheet: register, audience, honorifics, transliteration, verse-reference style |
| `profiles/source/<name>.yaml` | how the source is written (chosen by `source_profile` in `pipeline.yaml`; default `classical-arabic`): voice markers such as قيل / والصواب, chains of narrators, notation (﴿﴾, `{15}`, `[سورة: n]`, bold, headings), technical terms, honorifics; shown to all four prompts as `source` |
| `prompts/*.prompt` | one file per LLM step: YAML frontmatter (logical model, temperature, `response_model`) + Jinja2 body |

Prompts render with Jinja2 `StrictUndefined`: a missing context variable is a
hard error, never a silently empty prompt. `response_model:` names resolve
against `schemas.py` (`Glossary`, `Critique`, `TafsirTranslation`) — the LLM
literally cannot return the wrong shape.

## 8. Extending it

* **New LLM step** — add `prompts/<name>.prompt`, (optionally) a response
  model in `schemas.py`, a node class in `nodes/` that runs its items
  through `run_isolated`, and two lines in `flow.py`. It is cached and
  resumable automatically.
* **New deterministic check** — a node that reads the chunks and writes a
  `problems[...]` bucket; the aggregator picks the bucket up automatically.
* **New store key** — add the constant + doc row in `store.py`.
* **New language** — add `profiles/<code>.yaml`; it gets its own glossary
  file.

## 9. Known limitations (before a real book)

1. **Overlapping terms both enter the glossary** (`القرآن` and
   `مصحف القرآن`) — legitimate as separate entries, but the terminology
   check enforces both simultaneously.
2. **Word numbers are invisible** ("سبع آيات" vs "seven verses") — only
   digits and verse refs are checked.
3. **A shared glossary has a cost**: when a later book adds terms that also
   occur in an earlier book, re-running the earlier book re-translates the
   chunks containing those terms (that is what keeps them consistent).
4. **No budget guard** — set a LiteLLM `max_budget` before large runs.

## 10. Vendored code

* `src/tafsir_flow/qul_tafsir.py` — the project's QUL loader, vendored
  byte-identical except a 2-line provenance header. When the upstream copy
  changes, re-vendor manually; it remains the source of truth. Excluded
  from linting on purpose.

## 11. Changelog (highlights)

* **0.5.0** — one LLM step finds and translates glossary terms (GLiNER
  removed) into a persistent, hand-editable glossary file; resuming through
  a content-addressed result cache instead of store snapshots (harmless
  setting changes no longer force a redo; affected items are redone
  automatically); per-item failure isolation and a concurrency cap; the
  `character` fallback chunker removed.
* **0.4.0** — checkpoint/resume with per-step snapshots and per-item
  journals.
* **0.2.0** — full rewrite: services/nodes/graph layering, Chonkie
  chunking, glossary-first translation, deterministic checks, review loop,
  QUL round-trip export.
