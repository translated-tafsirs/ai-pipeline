from pocketflow import Node
from gliner import GLiNER
from dataclasses import dataclass, field

LABELS = [
    "religious terminology",
    "theological concept",
    "jurisprudential terminology",
    "scholar",
    "book title",
    "historical figure",
]

@dataclass
class Term:
    source_term: str
    translated_term: str|None = None
    alternatives: list[str] = field(default_factory=list)
    strict: bool = False


class ExtractTerms(Node):
    def prep(self, shared):
        text = shared['entry'].source
        return text, shared['term_model']

    def exec(self, prep_result):
        text, term_model = prep_result
        model = GLiNER.from_pretrained(term_model)

        entities = model.predict_entities(
            text,
            LABELS,
            threshold = 0.4
        )

        return entities

    def post(self, shared, prep_result, exec_result):
        shared['terms'] = exec_result
        return "default"
