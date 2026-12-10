"""Loading and rendering .prompt files.

Format (promptfoo-compatible, so prompts can later be reused for evals):

    ---
    name: translator            # referenced by nodes
    model: translator           # LOGICAL name resolved by config/llm.yaml
    temperature: 0.2
    response_model: TafsirTranslation   # optional: schemas class for instructor
    ---
    Jinja2 template body (StrictUndefined; missing vars are hard errors).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined, Template


@dataclass(frozen=True)
class PromptSpec:
    name: str
    model: str
    temperature: float
    response_model: str | None
    template: Template
    path: Path


class PromptLibrary:
    def __init__(self, prompts_dir: str | Path):
        self.dir = Path(prompts_dir)
        if not self.dir.exists():
            raise FileNotFoundError(f"Prompts directory not found: {self.dir}")
        self._specs: dict[str, PromptSpec] = {}
        for path in sorted(self.dir.glob("*.prompt")):
            spec = self._parse(path)
            self._specs[spec.name] = spec

    def _parse(self, path: Path) -> PromptSpec:
        raw = path.read_text(encoding="utf-8")
        frontmatter: dict = {}
        body = raw
        if raw.startswith("---"):
            parts = raw.split("\n---", 2)
            # parts[0] == '', parts[1] == frontmatter, parts[2] == body
            if len(parts) == 3:
                frontmatter = yaml.safe_load(parts[1].lstrip("-")) or {}
                body = parts[2].lstrip("\n")
        name = frontmatter.get("name", path.stem)
        env = Environment(
            undefined=StrictUndefined,
            keep_trailing_newline=True,
            autoescape=False,  # plain-text prompts; never render HTML from here
        )
        return PromptSpec(
            name=name,
            model=frontmatter.get("model", "translator"),
            temperature=float(frontmatter.get("temperature", 0.2)),
            response_model=frontmatter.get("response_model") or None,
            template=env.from_string(body),
            path=path,
        )

    def spec(self, name: str) -> PromptSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(
                f"Unknown prompt '{name}'. Available: {sorted(self._specs)}"
            ) from None

    def render(self, name: str, **context) -> str:
        return self.spec(name).template.render(**context)

    def __contains__(self, name: str) -> bool:
        return name in self._specs
