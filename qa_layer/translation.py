from __future__ import annotations
import json
from litellm import Router
from qul_tafsir import TafsirEntry

class Translator:
    def __init__(self, router: Router, prompt_file: str):
        self.router = router

    def translate(self, tafsir_entry: TafsirEntry) -> str:
        response = self.router.completion(
            model=self.config.backtranslator_model,
            prompt_id = "translator",
            prompt_variables = {

            },
        )

        content = response.choices[0].message.content
        return content
