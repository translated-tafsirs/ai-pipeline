from dataclasses import dataclass, field

from .extractor import ExtractorNode


@dataclass
class Term:
    source_term: str
    translated_term: str|None = None
    alternatives: list[str] = field(default_factory=list)
    strict: bool = False

class ExtractTermsNode(ExtractorNode):
    LABELS = [
        "religious concept",
        "theological term",
        "jurisprudential term",
        "quranic term",
        "tafsir terminology",
        "linguistic terminology",
        "scholarly terminology",
        "technical expression",
        "named person",
        "named place",
        "scriptural reference",
    ]

    def prep(self, shared):
        text = shared['entry'].to_markdown()
        return text, shared['term_model']

    def post(self, shared, prep_res, exec_res):
        shared["terms"] = exec_res
        return "default"
