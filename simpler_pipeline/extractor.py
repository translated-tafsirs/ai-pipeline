from gliner import GLiNER
from pocketflow import Node
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    start_char: int
    end_char: int


def iter_gliner_windows(
    model,
    text: str,
    labels: list[str],
    overlap: int = 64,
):
    prepared = model.prepare_batch(text, labels)

    if not prepared["tokens"]:
        return

    tokens = prepared["tokens"][0]
    starts = prepared["start_token_map"][0]
    ends = prepared["end_token_map"][0]

    window_size = model.config.max_len

    if not 0 <= overlap < window_size:
        raise ValueError(
            f"Overlap must be between 0 and {window_size - 1}"
        )

    step = window_size - overlap

    for first in range(0, len(tokens), step):
        last = min(first + window_size, len(tokens))

        start = starts[first]
        end = ends[last - 1]

        yield Chunk(
            text=text[start:end],
            start_char=start,
            end_char=end,
        )

        if last == len(tokens):
            break


class ExtractorNode(Node):
    def exec(self, prep_res):
        text, term_model = prep_res
        labels = self.__class__.LABELS
        model = GLiNER.from_pretrained(term_model, compile_torch_model=True)

        chunks = iter_gliner_windows(model,text,labels)

        entities = model.inference(
            [chunk.text for chunk in chunks],
            labels,
            batch_size=8,
        )

        print(entities)
