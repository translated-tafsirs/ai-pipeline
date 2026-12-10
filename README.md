# tafsir-flow

A **glossary-first translation pipeline** for classical tafsir, built on
[Pocket Flow](https://github.com/zvict/pocketflow). It takes QUL tafsir JSON
in, produces a translated QUL JSON out — with a run-wide term glossary,
deterministic number/terminology verification, and an agentic review loop.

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
| **Services** | `src/tafsir_flow/services/` | the outside world: LLMs, Chonkie, GLiNER2, prompt files | Pocket Flow |
| **Nodes** | `src/tafsir_flow/nodes/` | one step each: read store → work → write store | each other |
| **Graph** | `flow.py` | which node follows which | how nodes work |

Every node file opens with a header documenting its **ROLE / READS / WRITES /
PROMPT / DEGRADED** behavior. `store.py` is the contract sheet: every shared
key, who writes it, who reads it. If you read `flow.py` + `store.py`, you know
the whole system's shape; each node body is then self-explanatory.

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
| `AggregatorNode` | `last_problems`, `iter` | capped list, round count | reviewer, exporter |
| `ExporterNode` | `run_report` | dict | you |

`Passage` = one unique QUL `TafsirEntry` (a grouped ayah range).
`Chunk` = one LLM-budget piece of a passage, stamped with its verse context
(`context_ref`, `verses`) so every prompt is self-contained.

## 3. The design decisions that matter

**Chonkie for chunking.** `services/chunking.py` wraps Chonkie's
`RecursiveChunker` with Arabic-aware rules (paragraphs → sentences including
`؟` `؛` → clauses → words). Chunks fit a character budget *and* end at
sentence boundaries, so translations stay coherent and the exporter can
re-join them with spaces. A dependency-free `character` engine is the
fallback and keeps tests deterministic.

**One extractor, both sides (GLiNER2).** `services/extraction.py` +
`nodes/terms.py` are the GLiNER2 collapse: the *same* node class runs twice —
`side="source"` (Arabic, before translation) proposes glossary terms;
`side="target"` (translation, after critique) feeds the coverage check.
Labels and descriptions live in two plain dicts at the top of the service.
Without the ML stack (`pip install "tafsir-flow[ner]"`), extraction degrades
to a one-time warning and empty results — the pipeline still runs.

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
never decides to stop. Two invariants: every action string a node returns
must have a successor registered in `flow.py` (PocketFlow only *warns* about
missing ones and quietly ends), and the stopping rule lives only in the
aggregator.

**Degraded modes, stated honestly.** `--dry-run` runs an echo LLM: the
"translation" is the source text, the critic always finds nothing, the
reviewer keeps the text unchanged. That exercises the whole graph, the QUL
round trip, and the number checks — but NOT instructor parsing or critique
quality; those need real API keys. Same for GLiNER2: degraded ≠ validated.

## 4. Running it

```bash
pip install -e ".[dev]"          # + [ner] for GLiNER2 term extraction
cp .env.example .env 2>/dev/null || true   # put provider API keys in .env

tafsir-flow --dry-run            # whole graph offline, echo LLM
tafsir-flow --dry-run --limit 3  # first 3 passages only (smoke test)
tafsir-flow --profile en         # real run (models from config/llm.yaml)
tafsir-flow -v                   # debug logging

python -m tafsir_flow            # same as the tafsir-flow script
pytest -q                        # 28 tests, fully offline
ruff check src tests
```

Outputs land in `output/`: `<translated_source_name>.json` (QUL grouped JSON,
same ayah ranges, verse text carried over) and `run_report.json` (passage and
chunk counts, review rounds, problem totals, glossary size, degraded flags).

## 5. Configuration

| File | Controls |
|---|---|
| `config/pipeline.yaml` | loader paths, HTML hygiene, chunk budget, GLiNER2 model/threshold/glossary cap, loop cap, output |
| `config/llm.yaml` | LiteLLM router: logical names (`translator`, `critic`, `glossary`) → real providers, fallbacks, retries |
| `profiles/<code>.yaml` | target-language style sheet: register, audience, honorifics, transliteration, verse-reference style |
| `prompts/*.prompt` | one file per LLM step: YAML frontmatter (logical model, temperature, `response_model`) + Jinja2 body |

Prompts render with Jinja2 `StrictUndefined`: a missing context variable is a
hard error, never a silently empty prompt. `response_model:` names resolve
against `schemas.py` (`Glossary`, `Critique`, `TafsirTranslation`) — the LLM
literally cannot return the wrong shape.

## 6. Extending it

* **New LLM step** — add `prompts/<name>.prompt`, (optionally) a response
  model in `schemas.py`, a node class in `nodes/`, and two lines in
  `flow.py`.
* **Different chunker/extractor** — both are single-service adapters
  (`services/chunking.py`, `services/extraction.py`); swap the backend
  behind the same small interface.
* **New deterministic check** — a node that reads `chunks_by_id` and writes a
  `problems[...]` bucket; the aggregator picks it up automatically if you add
  the bucket to its merge order.
* **New language** — add `profiles/<code>.yaml`; extraction labels can be
  re-tuned in `services/extraction.py`.

## 7. Known limitations (before a real book)

1. **GLiNER2 on Classical Arabic is unvalidated.** These checkpoints are
   trained on modern text; tafsir morphology is out-of-distribution. Run a
   golden-set bake-off (~50 hand-labeled spans) before trusting the glossary.
2. **Word numbers are invisible** ("سبع آيات" vs "seven verses") — only
   digits and verse refs are checked.
3. **No checkpoint/resume** — a crash mid-run loses paid work.
4. **The recheck re-critiques every chunk**, not only the ones the reviewer
   touched — tripled critic cost per round on long tafsirs.
5. **No concurrency cap or budget guard** — every chunk fires at once; add a
   semaphore and a LiteLLM `max_budget` before large runs.
6. **Glossary is per-run** — no seed-glossary file, no persistence across
   runs of the same project.

## 8. Vendored code

`src/tafsir_flow/qul_tafsir.py` is the project's QUL loader, vendored
byte-identical except for a 2-line provenance header. It is excluded from
linting on purpose. When `upload/qul_tafsir.py` changes, re-vendor manually;
the upload remains the source of truth.
