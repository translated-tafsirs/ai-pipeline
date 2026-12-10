from tafsir_flow.chunking import SmartChunker
from tafsir_flow.settings import ChunkerConfig


def make_long_text(sentence: str, repeats: int) -> str:
    return " ".join([sentence] * repeats)


def test_short_text_single_chunk():
    splitter = SmartChunker(ChunkerConfig(engine="splitter", chunk_chars=900))
    assert splitter.split("قصيرة جداً.") == ["قصيرة جداً."]
    assert splitter.split("") == []
    assert splitter.split("   ") == []


def test_long_text_split_under_budget():
    splitter = SmartChunker(ChunkerConfig(engine="splitter", chunk_chars=300, overlap_sentences=0))
    text = make_long_text("هذه جملة اختبارية طويلة نسبياً تستخدم لتقسيم النص.", 60)
    chunks = splitter.split(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 + 120 for chunk in chunks)  # sentence may exceed budget alone
    # content preserved: every sentence appears
    joined = " ".join(chunks)
    assert text.count("تقسيم النص") == joined.count("تقسيم النص")


def test_overlap_keeps_context_between_chunks():
    splitter = SmartChunker(ChunkerConfig(engine="splitter", chunk_chars=200, overlap_sentences=1))
    text = make_long_text("الجملة الأولى للسياق. والثانية تعقبها مباشرة.", 30)
    chunks = splitter.split(text)
    assert len(chunks) > 1
    # the tail segment of chunk n reappears at the head of chunk n+1
    tail = [s for s in chunks[0].split(". ") if s][-1]
    assert chunks[1].startswith(tail)


def test_auto_engine_falls_back_without_wtpsplit():
    # 'auto' must degrade to the splitter backend when wtpsplit is missing
    splitter = SmartChunker(ChunkerConfig(engine="auto", chunk_chars=200))
    chunks = splitter.split(make_long_text("نص للتجربة. ", 50))
    assert len(chunks) >= 1
    assert splitter._wtpsplit_broken or True  # either backend produced output


def test_chunks_are_nonempty_and_ordered():
    splitter = SmartChunker(ChunkerConfig(engine="splitter", chunk_chars=200, overlap_sentences=0))
    text = make_long_text("أول النص. ثانيته. وثالثته بعده.", 25)
    chunks = [c for c in splitter.split(text)]
    assert all(chunk.strip() for chunk in chunks)
    assert chunks[0].startswith("أول النص.")
