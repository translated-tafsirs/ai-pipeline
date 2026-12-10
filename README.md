# tafsir-flow

A **Pocket Flow** pipeline for translating tafsir (Quranic exegesis) from
classical Arabic, built around the project's QUL utility (`qul_tafsir.py`).
QUL in, QUL out: grouped ayah ranges are preserved end-to-end — every grouped
tafsir passage is translated **once**, not once per ayah.

```
SourceLoader >> Chunker >> TermExtractor(source) >> TermTranslator
    >> NumberExtractor(source) >> Translator >> Critic
    >> TermExtractor(target) >> NumberExtractor(target) >> Aggregator
Aggregator - "fix"  >> Reviewer            (affected chunks only)
Aggregator - "done" >> Exporter
Reviewer   - "recheck" >> Critic           (loop, capped by Aggregator)
```

## Why each library (the decisions we made)

| Concern | Choice | Why |
| --- | --- | --- |
| Orchestration | `pocketflow-framework` | 100-line Node/Flow core; conditional transitions give the Aggregator↔Reviewer cycle; `AsyncParallelBatchNode` fans chunks out |
| LLM calls | `litellm` `Router` + `config/llm.yaml` | logical model names (`translator`, `critic`) → provider models, fallbacks, retries; swap providers without touching prompts |
| Structured output | `instructor.from_litellm` | typed `Glossary` / `Critique` / `TafsirTranslation` with automatic validation retries — no hand-parsed JSON |
| Term extraction | `gliner` — `NAMAA-Space/gliner_arabic-v2.1` (source), `knowledgator/gliner-x-base-v0.5` (target) | zero-shot LABELS taxonomy; dedicated Arabic model for the classical source side, multilingual model for target-language checks |
| Chunking | `wtpsplit` (SaT) + sentence packing | neural multilingual boundaries (robust on tashkeel-heavy classical text), then sentences packed under the token budget with overlap |
| Fallback chunking | `semantic-text-splitter` + regex sentence enders (`. ؟ ! ؛`) | zero-model mode; also drives GLiNER encoder-window packing (char-offset aware) |
| Numbers | pure Python (`tafsir_flow.arabic`) | Arabic-Indic/Persian digit normalization, verse refs as atomic tokens, multiset source↔target diff |
| Prompts | `.prompt` files (YAML frontmatter + Jinja2) | promptfoo-compatible, `StrictUndefined` so missing variables fail loudly; language profiles in `profiles/*.yaml` |
| QUL data | your `qul_tafsir.py` (vendored) | `unique_tafsir_entries()` is the unit of work; `export_qul_tafsir_json()` writes the translation back in QUL grouped format |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ner,chunker,dev]"   # full stack (torch); skip extras for wiring-only
cp .env.example .env                  # add OPENAI_API_KEY / ANTHROPIC_API_KEY

# 1. Offline wiring check — no keys, no models, deterministic echo LLM:
python -m tafsir_flow run --dry-run

# 2. Real run against the bundled sample:
python -m tafsir_flow run --profile en --cache

# 3. Your own data:
python -m tafsir_flow run \
  --tafsir data/my_tafsir.json \
  --script qul_quran_uthmani.json \
  --source-name tafsir_al_muyassar \
  --profile en --out-name tafsir_al_muyassar_en
```

Outputs land in `output/`:

- `<out-name>.json` — the translation as a **QUL grouped tafsir file** (same
  `group_key` / `ayah_keys` structure as the input; load it with your
  `load_qul_tafsir()`).
- `run_report.json` — glossary, unresolved problems, iteration count, stats.

Not installing torch yet? Everything degrades gracefully: GLiNER term
extraction is skipped with a warning and the chunker falls back to the
regex/`semantic-text-splitter` mode — the flow still runs (see the tests).

## The glossary-first design

1. **TermExtractor (source)** runs GLiNER with its `LABELS` taxonomy over
   source chunks; candidates accumulate across chunks.
2. **TermTranslator** makes ONE LLM call → canonical `Glossary`
   (`arabic -> english`) for the whole run.
3. **Translator** injects the glossary + language profile + the passage's
   Quran verses into every chunk call, so terminology stays consistent.
4. **TermExtractor (target)** re-extracts on the translation and checks
   glossary coverage; **NumberExtractor** diffs numeric content (verse refs +
   digit multisets) source vs target.
5. **Critic** (structured `Critique`) hunts faithfulness/terminology/number/
   honorific/register problems; the **Aggregator** dedupes, caps, and decides
   `fix` vs `done`; the **Reviewer** rewrites only affected chunks, then the
   flow **rechecks** — bounded by `review.max_iterations`.

## Configuration map

| File | Purpose |
| --- | --- |
| `config/pipeline.yaml` | chunker engine/budget, GLiNER models + threshold, glossary cap, review loop cap, output naming, disk cache |
| `config/llm.yaml` | LiteLLM `model_list` (logical → provider models), fallbacks, timeout |
| `profiles/<code>.yaml` | language profile: register, audience, honorifics policy (ﷺ …), transliteration, verse-ref style, glossary conventions |
| `prompts/*.prompt` | Jinja2 templates; frontmatter pins logical model, temperature, and the optional `response_model` |

Add a target language = add `profiles/<code>.yaml` (and optionally translate
the prompt bodies); no node code changes.

## Shared store (what flows between nodes)

`collection`, `passages`, `chunks` (+`chunks_by_id`), `source_terms`,
`term_candidates`, `glossary`, `source_numbers`, `translations` (on chunks),
`problems` (`critic` / `terminology` / `numbers`, overwritten per iteration),
`last_problems`, `iter`, `outputs`. Nodes keep **no** instance state across
hops (PocketFlow copies node instances per transition) — everything lives in
`shared`.

## Tests

```bash
python -m pytest          # 23 tests, fully offline (echo LLM, splitter chunker)
```

Covers: digit/tashkeel/verse-ref normalization, number diffs (both
directions), chunk budget + overlap + fallback, prompt rendering
(honorifics/glossary/context injection, strict undefined), target-side number
verification, and two end-to-end flow tests — the happy path (with QUL
round-trip through your loader) and the Aggregator↔Reviewer loop under a
sabotaged translator (cycle runs to the cap, terminates, still exports).

## Known v1 limitations / roadmap

- Numbers written as **words** ("سبع آيات", "seventy") aren't compared yet —
  digit/verse-ref content is.
- Term matching uses normalized containment, not word boundaries; NFKC folding
  for Arabic presentation forms (ﻟ ﺔ) is not applied.
- The recheck pass re-runs the Critic on **all** chunks, not only revised
  ones (simple, but costs extra calls on long runs).
- GLiNER zero-shot quality on classical tafsir terms is the biggest unknown —
  benchmark `gliner_arabic-v2.1` vs `gliner-x-*` on a small golden set before
  committing (the `LABELS` taxonomy lives in
  `nodes/extractors.py::TermExtractorNode`).
- Prompt evals: the `.prompt` files are promptfoo-compatible by construction.
- Per-passage `AsyncBatchFlow` fan-out for very large tafsirs.
