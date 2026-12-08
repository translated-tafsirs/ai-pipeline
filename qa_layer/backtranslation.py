from __future__ import annotations

import json

import litellm

from .config import QAConfig


SYSTEM_PROMPT = """Translate the English text into natural Modern Standard Arabic.

Rules:
- Preserve the meaning exactly.
- Do not add interpretation, explanation, or commentary.
- Do not correct, expand, or improve the source translation.
- Return JSON only: {"arabic": "..."}
"""


class BackTranslator:
    def __init__(self, config: QAConfig):
        self.config = config

    def backtranslate(self, english: str) -> str:
        response = litellm.completion(
            model=self.config.backtranslator_model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"english": english},
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=self.config.temperature,
            timeout=self.config.timeout,
            num_retries=self.config.max_retries,
            response_format={"type": "json_object"},
            drop_params=True
        )

        content = response.choices[0].message.content

        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(
                f"Backtranslator returned invalid JSON: {content!r}"
            ) from exc

        arabic = payload.get("arabic")

        if not isinstance(arabic, str) or not arabic.strip():
            raise ValueError("Backtranslator returned an empty or invalid Arabic field.")

        return arabic.strip()