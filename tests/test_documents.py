"""Tafsir HTML -> Markdown (footnotes, paragraphs) and the export join."""

from __future__ import annotations

from tafsir_flow.documents import build_passages, join_translation
from tafsir_flow.markdown import markdownify, remove_footnotes
from tafsir_flow.qul_tafsir import AyahCollection, TafsirEntry
from tafsir_flow.schemas import Chunk
from tafsir_flow.services.chunking import DocumentChunker
from tafsir_flow.settings import ChunkerConfig


def md(html: str) -> str:
    return markdownify(html, strip_footnotes=True)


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


def test_footnotes_kept_unless_asked():
    assert markdownify("<p>نص [[حاشية]]</p>") == "نص [[حاشية]]"


def test_footnotes_removed_before_tags():
    html = "<p>نص [[حاشية <b>فيها</b> وسم]] باق.</p><p>آخر.</p>"
    assert md(html) == "نص باق.\n\nآخر."


# --- HTML -> Markdown ------------------------------------------------------


def test_paragraphs_kept():
    assert md("<p>أول.</p><p>ثاني.</p>") == "أول.\n\nثاني."


def test_saadi_indented_break_is_a_wrap_flush_break_is_a_paragraph():
    html = (
        '<div lang="ar" class="ar ">\n<span class="brown">{15}</span>سطر أول\n'
        "                        يكمل هنا.\nواعلم: فقرة ثانية.</div>\n"
        '<div lang="ar">فقرة ثالثة.</div>'
    )
    assert md(html) == "{15} سطر أول يكمل هنا.\n\nواعلم: فقرة ثانية.\n\nفقرة ثالثة."


def test_heading_is_atx_at_its_level():
    html = "<h3>ذكر <span>من</span> قال ذلك:</h3><p>حدثنا.</p><h2>باب</h2>"
    assert md(html) == "### ذكر من قال ذلك:\n\nحدثنا.\n\n## باب"


def test_bold_kept():
    assert md("<p>قوله: <b>الحمد لله</b> أي</p>") == "قوله: **الحمد لله** أي"


def test_spans_do_not_glue_words():
    html = '<p><span class="brown">{15}</span>ثم أخبر عن &quot;هذا&quot;</p>'
    assert md(html) == '{15} ثم أخبر عن "هذا"'


def test_no_space_before_punctuation():
    assert md("<p><span>كذا</span>، وقال <span>كذا</span>.</p>") == "كذا، وقال كذا."


def test_nothing_escaped():
    assert md("<p>a * b _c_ # d</p>") == "a * b _c_ # d"


def test_empty_blocks_dropped():
    assert md("<p></p><div> </div><p>نص</p><h3></h3><p><b> </b></p>") == "نص"


def test_entry_to_markdown_uses_the_tafsir_converter():
    entry = TafsirEntry(
        source="t", text="<p>أ [[ح]]</p><p><b>ب</b></p>", group_key="1:1", ayah_keys=("1:1",)
    )
    assert entry.to_markdown() == "أ [[ح]]\n\n**ب**"
    assert entry.to_markdown(strip_footnotes=True) == "أ\n\n**ب**"


def test_build_passages_gives_markdown_without_footnotes():
    collection = AyahCollection()
    collection.add_tafsir("t", "<p>أول [[حاشية]].</p><h3>باب</h3><p>ثان.</p>", "1:1")
    (passage,) = build_passages(collection, "t")
    assert passage.text == "أول.\n\n### باب\n\nثان."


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
        _chunk(1, "وسط.", "  "),
        _chunk(2, "آخر.", "Three."),
    ]
    assert join_translation(chunks) == "One.\n\nThree."


def test_chunks_of_converted_text_end_on_paragraphs():
    paragraph = "هذه جملة عربية طويلة بعض الشيء. " * 12
    text = md("".join(f"<p>{paragraph}</p>" for _ in range(4)))
    pieces = DocumentChunker(ChunkerConfig(chunk_chars=900)).split(text)
    assert "".join(pieces) == text
    assert all(p.endswith("\n\n") for p in pieces[:-1])
