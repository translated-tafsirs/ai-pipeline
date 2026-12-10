"""Chunking: chonkie engine (Arabic rules) + character fallback."""

from tafsir_flow.services.chunking import DocumentChunker, _character_windows
from tafsir_flow.settings import ChunkerConfig


def test_short_text_is_one_chunk(chunker):
    assert chunker.split("جملة قصيرة.") == ["جملة قصيرة."]


def test_empty_text_has_no_chunks(chunker):
    assert chunker.split("   ") == []


def test_chonkie_respects_budget_and_sentence_bounds():
    chunker = DocumentChunker(ChunkerConfig(engine="chonkie", chunk_chars=200))
    text = ("قال المفسرون: إن الآية عظيمة؟ نعم! وذكر العلماء فضلها؛ "
            "وقال مجاهد: من قرأها لم يزله شيطان. " * 8)
    chunks = chunker.split(text)
    assert len(chunks) > 1
    assert all(len(c) <= 200 + 1 for c in chunks)  # +1: delimiter kept with prev piece
    # every chunk ends at a sentence/clause boundary, never mid-word
    assert all(c.rstrip()[-1] in ".؟!؛،" for c in chunks)


def test_character_engine_fallback():
    chunker = DocumentChunker(ChunkerConfig(engine="character", chunk_chars=50))
    text = " ".join(f"word{i}" for i in range(40))
    chunks = chunker.split(text)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks) == text  # lossless round trip


def test_character_windows_back_off_to_space():
    text = "aaa bbb ccc ddd"
    assert _character_windows(text, 7) == ["aaa", "bbb ccc", "ddd"] or (
        _character_windows(text, 7) == ["aaa bbb", "ccc ddd"]
    )
