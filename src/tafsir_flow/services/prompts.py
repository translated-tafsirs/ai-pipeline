"""Prompt rendering: .prompt files = YAML frontmatter + Jinja2 template.

Every LLM step in the pipeline is described by one ``prompts/<name>.prompt``
file. Frontmatter (between the --- lines) carries the metadata::

    ---
    name: translator          # unique id, = file stem
    model: translator         # LOGICAL model name, resolved by the router
    temperature: 0.2
    response_model: TafsirTranslation   # pydantic class in schemas.py
    ---

The body is a Jinja2 template. Rendering uses ``StrictUndefined``, so a
missing context variable is a hard error — never a silent empty string
in a prompt that costs money.

This module knows nothing about Pocket Flow or the LLM; nodes call
``prompts.render(...)`` and hand the result to ``services/llm.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined, Template


@dataclass(frozen=True)
class PromptSpec:
    """Metadata of one .prompt file (from its frontmatter)."""

    name: str
    model: str                 # logical model name (config/llm.yaml maps it)
    temperature: float
    response_model_name: str | None   # key into schemas.RESPONSE_MODELS


class PromptLibrary:
    """Loads and renders every .prompt file in a directory."""

    def __init__(self, prompts_dir: Path) -> None:
        self._env = Environment(undefined=StrictUndefined, autoescape=False)
        self._specs: dict[str, PromptSpec] = {}
        self._templates: dict[str, Template] = {}
        for path in sorted(Path(prompts_dir).glob("*.prompt")):
            spec, template = _parse(path, self._env)
            self._specs[spec.name] = spec
            self._templates[spec.name] = template

    def spec(self, name: str) -> PromptSpec:
        return self._specs[name]

    def render(self, name: str, **context) -> tuple[str, PromptSpec]:
        """Render the template body. Returns (prompt text, spec)."""
        spec = self.spec(name)
        text = self._templates[name].render(**context)
        return text, spec


def _parse(path: Path, env: Environment) -> tuple[PromptSpec, Template]:
    """Split frontmatter from body and validate the required keys."""
    raw = path.read_text(encoding="utf-8")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{path}: expected '---\\n...frontmatter...\\n---' header")
    meta = yaml.safe_load(parts[1]) or {}
    for key in ("name", "model"):
        if key not in meta:
            raise ValueError(f"{path}: frontmatter is missing '{key}'")
    spec = PromptSpec(
        name=meta["name"],
        model=meta["model"],
        temperature=float(meta.get("temperature", 0.0)),
        response_model_name=meta.get("response_model"),
    )
    template = env.from_string(parts[2])
    return spec, template
