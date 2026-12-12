# tafsir-flow

A **glossary-first translation pipeline** for classical tafsir, built on
[Pocket Flow](https://github.com/The-Pocket/PocketFlow). It takes QUL tafsir
JSON in and produces a translated QUL JSON out, with a persistent glossary
that grows across runs, deterministic number/terminology verification, an
agentic review loop, and **resumable runs**: every LLM result is recorded,
so an interrupted or re-configured run never pays twice for the same work.

```
load → chunk → glossary (find terms per passage, decide them for the book, saved to a file)
     → translate → critique
     → terminology check → number check → sanity check
     → aggregate ──fix──▶ review ──recheck──▶ critique   (loop while a major problem is open, max_iterations rounds)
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
| `SanityCheckNode` | `problems["sanity"]` | `list[Problem]` | aggregator |
| `AggregatorNode` | `last_problems`, `iter` | all problems of the round (open ones after the last), round count | reviewer, exporter |
| `ExporterNode` | `run_report` | dict | you |

`Passage` = one unique QUL `TafsirEntry` (a grouped ayah range).
`Chunk` = one LLM-budget piece of a passage, stamped with its verse context
(`context_ref`, `verses`) so every prompt is self-contained.

The store is never saved; resuming works through the result cache (§4).

## 3. The glossary (`glossary_file.py`, `nodes/glossary.py`)

The glossary step works in three parts:

1. **Find.** One LLM call per **batch** of chunks (consecutive chunks of one
   passage, up to `glossary.batch_chars`, 10,500 by default) lists the
   batch's new terms, in Arabic only (`prompts/glossary.prompt`). Each call
   is told which terms in its batch are already in the glossary. CAMeL Tools
   drops terms that are not in the text or are not noun phrases.
2. **Places.** The same term proposed by several batches is one candidate.
   The code finds every place it occurs in the run's text, by lemma and
   vowel marks, and keeps the count and up to `glossary.contexts` (5)
   places spread over the text. Only places where the term stands alone
   count: inside a longer term (الحسن in الحسن البصري) the translator gets
   the longer one, so those places would mislead the decision. A term
   found only inside longer terms is dropped.
3. **Decide.** One call per `glossary.decide_terms` (20) candidates decides
   each term's translation from those places
   (`prompts/glossary_decide.prompt`). Where the places show different
   senses, the term gets one translation per sense, each with a note on
   when it applies; an ordinary word is left out. A sense that copies
   the translation of a longer term containing it (الحسن as "Hasan
   el-Basrî", the rendering of الحسن البصري) says who someone is, not
   what the text says, and is dropped. A term left without a translation
   is kept with `"ignore": true`, so a later or resumed run does not ask
   about it again. A term's translation is
   so chosen from the whole run, not from the one passage that first
   mentioned it.

**Senses.** باب is "chapter" in a heading and "category" in من باب. A prompt
shows such a term with every sense (`chapter (a heading) | category (من
باب: …)`) and the translator picks; the terminology check accepts any of
them; the review file's `sense_choices` lists which one each passage used
(found in the output by the code), so a reviewer can check the pick. Where
vowel marks or the lemma already tell the senses apart (سُنَّة, سَنَة), the
matcher separates them; where a fixed phrase does (يوم الدين), a longer
entry wins. A profile's `fixed` entry can list senses too
(`سنة: [{translation: sunnah, when: …}, {translation: year, when: …}]`).

The glossary is a JSON file, `output/glossary/<language>.json` by default
(`glossary.path`). Every run reads it first, and it is saved — atomically,
pretty-printed, sorted — before translation starts, so the whole run
translates with one complete glossary. Point several tafsirs at the same
file and they share their terminology.

* **Add-only.** The pipeline never changes an existing entry. To fix a
  translation or add a sense, edit the file; your version is kept and used.
  A version 1 file (one `"translation"` per entry) still loads, as one
  sense per entry, and is saved as version 2 (`"senses": [...]`).
* **To drop a term,** set `"ignore": true` on it. Deleting the entry would
  let the next run add it back.
* Entries are keyed by the normalized Arabic (no diacritics), so variants
  of a term are one entry. When two batches propose the same new term, the
  earlier batch in the text wins, so results don't depend on timing.
* Prompts get only the entries that occur in their chunk, so they stay
  small however large the glossary grows.
* **To skip the glossary step,** set `glossary.enabled: false` or pass
  `--no-glossary`. No glossary LLM calls are made; prompts get only the
  profile's fixed terms and the entries already in the file. Terms and
  names are then less consistent across the book.
* **Terms are found by lemma, not by substring** (`term_match.py`, with the
  [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools) morphological
  analyzer). `علم` (knowledge) is found in العلم، بالعلم، علمه، علما but not
  in أعلم، يعلمون، العلماء; `حد` is not found in حدثنا or واحد; `نبي` is found
  in the broken plural الأنبياء. Where terms overlap, the longest wins:
  inside `مصحف القرآن` the term `القرآن` is not separately enforced. On Ibn
  Kathir (3,500-character chunks) this removed a third of the matches substring matching made, all
  false. The rules and the measurements behind them are in the module
  header.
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

**Sanity checks** (`SanityCheckNode`, same file) catch translations that are
broken rather than merely imperfect:

| Check | Severity |
|---|---|
| empty translation | major |
| prompt text leaked into the output (`<tafsir>`, `# Translation Instructions`, ...) | major |
| source has 3+ paragraphs, translation has 1 (paragraphs collapsed) | major |
| a word followed by its meaning in parentheses (`*gışâve* (perde)`), which the profiles forbid | major |
| different number of headings | minor |

There is deliberately **no length-ratio check**: how long a translation
should be differs by language and by passage, and without real translations
to calibrate on it would flag good text.

**The review loop is owned by one node.** `AggregatorNode` merges and dedupes
all problem buckets (no cap: every problem is kept), increments the round counter, and
returns `"fix"` or `"done"`. `ReviewerNode` always returns `"recheck"`; it
never decides to stop. Every action string a node returns must have a
successor registered in `flow.py` (the graph engine only *warns* about
missing ones and quietly ends).

**Dry run, stated honestly.** `--dry-run` uses `EchoLLM` (`llm.py`): the
"translation" is the source text, the glossary step finds no terms (the
profile's fixed renderings are still added), the terminology check is off,
the critic always finds nothing, the reviewer keeps the text unchanged. That
exercises the whole graph, the QUL round trip, the cache, and the number
checks — but NOT instructor parsing or output quality; those need real API
keys.

## 6. Running it

```bash
pip install -e ".[dev]"
pip install --no-deps "camel-tools==1.6.*"   # Arabic morphology (see below)
camel_data -i morphology-db-msa-r13          # its 40 MB database, once per machine
cp .env.example .env             # put provider API keys in .env

tafsir-flow --dry-run            # whole graph offline, echo LLM
tafsir-flow --dry-run --limit 3  # first 3 passages only (smoke test)
tafsir-flow                      # real run (models from config/llm.yaml)
tafsir-flow --profile en         # target language (default: `profile` in pipeline.yaml)
tafsir-flow --output-name ibn-kathir_en   # name of the translation and its files
tafsir-flow --fresh              # ignore recorded LLM results
tafsir-flow --no-glossary        # no glossary LLM calls (fixed terms and existing file only)
tafsir-flow -v                   # debug logging

python -m tafsir_flow            # same as the tafsir-flow script
pytest -q                        # all tests, fully offline
ruff check src tests
```

**Why `--no-deps` for CAMeL Tools:** its package requires torch and
transformers (gigabytes), which the morphological analyzer never uses; the
few small packages the analyzer does need are in `pyproject.toml`. pip will
print that torch and friends are "missing" — expected. The database
(`calima-msa-r13`) is GPL v2 and is downloaded, not shipped with this code;
the `light` bundle of `camel_data` would add a database under an LDC
licence, which is not used.

Point `loader.tafsir_path` at a real book (`tafsirs/tafsir-*.json`) for a
production run. Outputs are named `<source>_<language>` unless
`output.translated_source_name` or `--output-name` says otherwise, and land in
`output/`: `<translated_source_name>.json`
(QUL grouped JSON, same ayah ranges, verse text carried over),
`<translated_source_name>_review.json` (the passages a person should check),
`run_report.json` (counts, review rounds, open problems, passages needing
review, glossary size, LLM calls and cache hits per step), `glossary/<language>.json`, and `checkpoint/`
(the recorded LLM results).

### Output contract (what the review server reads)

| File | Shape |
|---|---|
| `<name>.json` | QUL grouped tafsir JSON, same keys and ayah ranges as the source, translated `text` |
| `<name>_review.json` | `{"version": 1, "passages": [entry, ...], "sense_choices": [...]}`, passages in source order (below) |
| `glossary/<language>.json` | the glossary (§3); hand-editable, `"ignore": true` drops a term |
| `run_report.json` | summary of the run, for humans and dashboards |

A passage is in the review file when the translator recorded an uncertainty,
or a *major* problem was still open after the last review round. Each entry:

```json
{
  "group_key": "2:1",
  "ayah_keys": ["2:1", "2:2"],
  "reasons": ["uncertainty", "open_major_problem"],
  "uncertainties": [
    {"chunk_id": "...", "arabic": "short excerpt", "rendering": "how it was rendered",
     "reason": "why it is uncertain"}
  ],
  "open_problems": [
    {"chunk_id": "...", "kind": "faithfulness | terminology | number | reference | style | structure | language | other",
     "severity": "minor | major", "quote": "span from the translation",
     "explanation": "...", "suggestion": "..."}
  ]
}
```

`sense_choices` has one item per chunk in which a glossary term with
several senses occurs: `{"group_key", "chunk_id", "arabic", "senses":
[{"translation", "when"}], "used": [translations found in the output]}`.
An empty `used` means no listed sense was used there.

`group_key` and `ayah_keys` match the keys in `<name>.json`, so a review
item points straight at the passage to edit. `version` goes up only when an
existing field changes meaning or is removed (adding a field keeps it), so
the review server can refuse a file it does not understand.

### Demo: Tafsir Ibn Abī Zamanīn in English and Turkish (Claude Haiku 5.5)

`config/demo.yaml` translates Tafsir Ibn Abī Zamanīn with Claude Haiku 5.5
(`config/llm-claude.yaml`) into `output/demo/`. The model calls are paid
from the monthly Claude API credits of a Claude Max plan: in claude.ai,
Settings → Billing → API credits, link a Claude Console organization,
create an API key there and put it in `.env` as `ANTHROPIC_API_KEY`. When
the credits run out, requests stop; nothing is charged.

```bash
tafsir-flow --config config/demo.yaml --profile en --limit 5   # check first
tafsir-flow --config config/demo.yaml --profile en
tafsir-flow --config config/demo.yaml --profile tr
```

The book is 5,954 short passages (5,186 chunks): about 16,000 calls per
language, roughly $8 on Haiku 5.5 and 7–8 hours at 4 calls in flight
(estimates). An interrupted run continues where it stopped (§4). If the
first run fails with an error about `tool_choice` or tools, set
`structured_mode: json` in `config/llm-claude.yaml`.

`profiles/tr.yaml` follows Diyanet conventions ("Allah", (s.a.v.), surah
names such as `[Hicr: 87]`, DİA transliteration); have a Turkish reader
check the first passages. The terminology check matches glossary
renderings as substrings, so Turkish suffixes are fine (`tefsir` in
`tefsirinde`), but consonant changes are not (`kitap` vs `kitabı`) and are
reported as problems.

## 7. Configuration

| File | Controls |
|---|---|
| `config/pipeline.yaml` | loader paths, chunk budget, glossary file and batch size, loop cap, checkpointing, LLM concurrency, output |
| `config/llm.yaml`, `config/llm-claude.yaml` | LiteLLM router: logical names (`translator`, `critic`, `glossary`) → real providers, fallbacks, retries |
| `profiles/<code>.yaml` (`en`, `tr`) | target-language style sheet: `register`, `honorifics`, `fixed` (Arabic → fixed rendering, e.g. الله → Allah, توحيد → tawḥīd; added to the glossary each run, so a prompt sees one only where its word occurs; an entry already in the glossary file wins) and `style` (a few short rules). A rule or example in `style` is read on every call and tends to be applied whether or not it fits the passage, so keep it short and general |
| `profiles/source/<name>.yaml` | how the source is written (chosen by `source_profile` in `pipeline.yaml`; default `classical-arabic`): `notes`: who holds a view (قيل / والصواب), chains of narrators, ﴿﴾ quotations, brackets, headings and bold; shown to the translator, critic and reviewer as `source` |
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
* **New language** — copy `profiles/en.yaml` to `profiles/<code>.yaml` and
  rewrite it for that language. Nothing else in the pipeline assumes
  English:
  * `code` must be an ISO 639-1 code (`zh`, `ur`, `fr`, `pt-BR`): it names
    the glossary and output files.
  * Every key of `en.yaml` is required; a missing one is an error at start,
    listing what is missing.
  * Chunk translations are joined with a space, or with none between
    Chinese/Japanese characters (Unicode line-break classes decide this;
    Korean keeps its spaces).
  * The number check compares digits, so ask for digits in `style`
    (`70`, not `七十`) if you want numbers checked; Arabic-Indic and Persian
    digits are understood.

## 9. Known limitations (before a real book)

1. **Homographs stay ambiguous.** Unvowelled Arabic cannot tell `سنة`
   (year) from `سنة` (sunna), or `علم` (knowledge) from `علم` (flag),
   without reading the sentence, so both readings match. A wrong demand
   from the terminology check then shows up in the review file. Only the
   Arabic side is matched by lemma; the translation side is a substring
   check (forgiving of plurals, works for Chinese).
2. **Word numbers are invisible** ("سبع آيات" vs "seven verses") — only
   digits and verse refs are checked.
3. **A shared glossary has a cost**: when a later book adds terms that also
   occur in an earlier book, re-running the earlier book re-translates the
   chunks containing those terms (that is what keeps them consistent).
4. **No budget guard in the code.** Run on the free tier with **billing
   disabled** on the Google Cloud project behind your API key: then a
   request over the free limits is refused (HTTP 429), never charged. A
   step whose daily quota runs out stops; everything finished is recorded
   (§4), so running again after the quota resets continues where it
   stopped. Free limits are per project, not per key, and reset at
   midnight Pacific time; check them on the project's rate-limit page in
   AI Studio.

## 10. Vendored code

* `src/tafsir_flow/qul_tafsir.py` — the project's QUL loader, vendored
  byte-identical except a 2-line provenance header. When the upstream copy
  changes, re-vendor manually; it remains the source of truth. Excluded
  from linting on purpose.

## 11. Changelog (highlights)

* **0.6.0** — feature-complete for the review server. Footnotes and
  paragraphs kept; HTML → Markdown through a custom markdownify converter;
  a source profile for classical Arabic; verse citations kept in the
  source's shape (`[al-Ḥijr: 87]`); translator uncertainties and a
  `<name>_review.json` of passages to check; truncated responses detected;
  output name configurable (`--output-name`); sanity checks (empty, leaked
  prompt text, collapsed paragraphs, headings);
  chunk translations joined without spaces for Chinese/Japanese; profiles
  validated at load; glossary terms found by lemma (CAMeL Tools) instead of
  substring, longest term winning where terms overlap. Then: a versioned
  review file; a Turkish profile; "Allah" and transliteration rules in the
  English profile; shorter prompts (about a third of the words, no example terms) and
  profiles; fixed renderings that join the glossary instead of
  being listed in every prompt; glossary terms not found in their passage
  dropped; the critic no longer sees the glossary (the code checks terms);
  a leading "the/a/an" not required by the terminology check;
  glossary terms vetted with CAMeL Tools (only noun phrases; one entry per
  lemma; glosses in parentheses cut) and matched using the text's vowel
  marks (الْجِنَّة is not الْجَنَّة); critic problems must quote the
  translation; only major problems start a rewrite; the lingua language check removed (it misread
  transliterated English as Tagalog); a stricter glossary prompt; Claude (Haiku 5.5) config
  for a demo run, with `structured_mode` (tools or JSON) per model.
  Then, from repeated runs of the 20-passage demo: the translator first
  notes what a passage can lose (words it explains, contrasted readings,
  glosses between verse pieces), then translates; where the text explains
  a word or a reading, that word is shown in transliteration; plain glosses
  stay plain English; a glossary term that does not fit its sense in one
  passage may be translated by sense if the translator records it as an
  uncertainty naming the glossary rendering (the terminology check then
  leaves it to the reviewer); equal-length glossary matches resolved the
  same way on every run (they were in set order, so a rerun could change a
  prompt and miss the cache); case forms of one term merged. Then: a
  book-level glossary step (find per passage, decide each term once from
  the places it occurs in the whole run) and glossary terms with several
  senses, each with when it applies (glossary file version 2; the review
  file's `sense_choices`); a term written with ال read with the article
  (الباب is باب, not أَلْباب), and by its own lemma only (الآخرة no longer
  matches الآخر in اليوم الآخر); a term's places leave out where it is part
  of a longer term (al-Hasan was decided as "al-Hasan al-Basri" from الحسن
  البصري and added the nisba to every al-Hasan), and close occurrences
  share one place; a term's sense that copies a longer term's translation
  dropped; terms decided to need no fixed translation kept as ignored
  (they were asked about again on every resume); a sanity check for a
  word's meaning in parentheses, which the critic did not catch; the
  terminology check skips terms inside the profile's honorifics (الله in
  ﷺ, which a Turkish translation renders "(s.a.v.)"), and accepts a
  rendering whose last letter a suffix changed (karşılık in karşılığı).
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
