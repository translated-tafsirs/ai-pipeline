"""Services: everything that talks to the outside world.

* ``prompts``   — render .prompt templates (Jinja2 + frontmatter)
* ``llm``       — LiteLLM router + instructor (or offline echo mode)
* ``chunking``  — Chonkie chunking with Arabic-aware rules
* ``extraction``— GLiNER2 zero-shot term extraction (degradable)

Services have NO Pocket Flow imports: they are plain classes a node can
hold, and testable without a graph.
"""
