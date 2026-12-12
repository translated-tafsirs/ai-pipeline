"""Source cleaning (footnotes, HTML -> paragraphs) and the export join."""

from __future__ import annotations

from tafsir_flow.documents import clean_source, join_translation, remove_footnotes, strip_html
from tafsir_flow.schemas import Chunk
from tafsir_flow.services.chunking import DocumentChunker
from tafsir_flow.settings import ChunkerConfig

# --- footnotes -------------------------------------------------------------


def test_footnote_removed():
    assert remove_footnotes("قال الله [[في د: \"وهي\".]] تعالى") == "قال الله   تعالى"


def test_footnote_with_tags_and_nesting_removed():
    text = 'أول [[ساقط من ﴾</span>ب". [[زيادة من ف، أ.]] ]] آخر'
    assert remove_footnotes(text).split() == ["أول", "آخر"]


def test_unclosed_footnote_keeps_the_text():
    assert remove_footnotes("أول [[ثاني ثالث").split() == ["أول", "ثاني", "ثالث"]


def test_stray_closer_dropped():
    assert remove_footnotes("أول ]] ثاني").split() == ["أول", "ثاني"]


def test_text_without_footnotes_untouched():
    text = "قوله [الْحِجْرِ: ٨٧] وفيه"
    assert remove_footnotes(text) == text


# --- HTML -> paragraphs ----------------------------------------------------


def test_paragraphs_kept():
    assert strip_html("<p>أول.</p><p>ثاني.</p>") == "أول.\n\nثاني."


def test_div_paragraphs_with_hard_wraps():
    # as-Saadi: one <div> per paragraph, lines hard-wrapped and indented.
    html = (
        '<div lang="ar" class="ar ">سطر أول\n      يكمل هنا.</div>\n'
        '<div lang="ar">فقرة ثانية.</div>'
    )
    assert strip_html(html) == "سطر أول يكمل هنا.\n\nفقرة ثانية."


def test_heading_becomes_markdown():
    html = "<h3>ذكر <span>من</span> قال ذلك:</h3><p>حدثنا.</p>"
    assert strip_html(html) == "### ذكر من قال ذلك:\n\nحدثنا."


def test_inline_tags_dropped_without_gluing_words():
    html = '<p><span class="brown">{15}</span>ثم أخبر <b>عن</b> &quot;هذا&quot;</p>'
    assert strip_html(html) == '{15} ثم أخبر عن "هذا"'


def test_no_space_before_punctuation():
    assert strip_html("<p><span>كذا</span>، وقال <b>كذا</b>.</p>") == "كذا، وقال كذا."


def test_empty_blocks_dropped():
    assert strip_html("<p></p><div> </div><p>نص</p><h3></h3>") == "نص"


def test_clean_source_removes_footnotes_before_tags():
    html = "<p>نص [[حاشية <b>فيها</b> وسم]] باق.</p><p>آخر.</p>"
    assert clean_source(html) == "نص باق.\n\nآخر."


def test_clean_source_without_html_still_removes_footnotes():
    assert clean_source("<p>نص [[حاشية]]</p>", html_enabled=False) == "<p>نص  </p>"


# --- chunk boundaries and the export join -----------------------------------


def _chunk(index: int, text: str, translation: str) -> Chunk:
    return Chunk(chunk_id=f"p#c{index}", passage_id="p", index=index, text=text,
                 translation=translation)


def test_join_uses_blank_line_after_paragraph_end():
    chunks = [
        _chunk(1, "جملة ثانية.", "Second sentence."),
        _chunk(0, "فقرة أولى.\n\n", "First paragraph."),
    ]
    assert join_translation(chunks) == "First paragraph.\n\nSecond sentence."


def test_join_uses_space_inside_a_paragraph():
    chunks = [_chunk(0, "جملة أولى. ", "One."), _chunk(1, "جملة ثانية.", "Two.")]
    assert join_translation(chunks) == "One. Two."


def test_join_skips_empty_translations_but_keeps_the_break():
    chunks = [
        _chunk(0, "أول.\n\n", "One."),
        _chunk(1, "وسط.\n\n", "  "),
        _chunk(2, "آخر.", "Three."),
    ]
    assert join_translation(chunks) == "One.\n\nThree."


def test_chunks_of_cleaned_text_end_on_paragraphs():
    paragraph = "هذه جملة عربية طويلة بعض الشيء. " * 12
    html = "".join(f"<p>{paragraph}</p>" for _ in range(4))
    text = clean_source(html)
    pieces = DocumentChunker(ChunkerConfig(chunk_chars=900)).split(text)
    assert "".join(pieces) == text
    assert all(p.endswith("\n\n") for p in pieces[:-1])
