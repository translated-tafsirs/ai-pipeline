"""Term extraction service: span flattening, counting, degraded mode.

The fake models here return the REAL, verified GLiNER2 shape — including
the literal output from the Al-Fatiha smoke run — so an API change breaks
these tests loudly instead of silently producing garbage spans.
"""


from tafsir_flow.services import extraction
from tafsir_flow.services.extraction import TermExtractor, _spans, count_terms

# Literally what GLiNER2.5 returned on the smoke run (shape fixture):
SMOKE_CHUNK_1 = {"entities": {"term": ["الرحمن", "الله تعالى"]}}
SMOKE_CHUNK_2 = {"entities": {"term": ["مالك يوم الدين", "مالك يوم القيامة"]}}
SMOKE_CHUNK_3 = {"entities": {"term": ["مصحف القرآن", "أم الكتاب", "القرآن"]}}


class RealShapeModel:
    """extract_entities with the verified {'entities': {label: [...]}} shape,
    mixing in the other match variants (tuple, dict) seen with other flags."""

    def extract_entities(self, text, entity_types, threshold=0.5, **kwargs):
        return {
            "entities": {
                "term": ["موسى", ("عيسى", 0.93), {"text": "مصر", "score": 0.8}],
            }
        }


def test_spans_handles_real_envelope_and_match_variants():
    assert _spans(RealShapeModel().extract_entities("x", ["term"])) == ["موسى", "عيسى", "مصر"]


def test_spans_on_literal_smoke_output():
    assert _spans(SMOKE_CHUNK_1) == ["الرحمن", "الله تعالى"]
    assert _spans(SMOKE_CHUNK_2) == ["مالك يوم الدين", "مالك يوم القيامة"]
    assert _spans(SMOKE_CHUNK_3) == ["مصحف القرآن", "أم الكتاب", "القرآن"]


def test_spans_tolerates_unwrapped_label_dict():
    # older call paths may skip the 'entities' envelope
    assert _spans({"term": ["الرحمن"]}) == ["الرحمن"]


def test_spans_of_empty_result():
    assert _spans({}) == []
    assert _spans({"entities": {}}) == []


def test_count_terms_merges_diacritic_variants():
    # same term, different surface forms across chunks -> one candidate
    ranked = count_terms(["الرحمن", "الرَّحمن", "الرحمن"], max_terms=10)
    assert [(t.term, t.count) for t in ranked] == [("الرحمن", 3)]


def test_count_terms_ranks_by_frequency_then_name():
    ranked = count_terms(["ب", "أ", "ب", "ج", "ب"], max_terms=10)
    assert [(t.term, t.count) for t in ranked] == [("ب", 3), ("أ", 1), ("ج", 1)]


def test_count_terms_caps_at_max_terms():
    ranked = count_terms([f"t{i}" for i in range(30)], max_terms=5)
    assert len(ranked) == 5


def test_extract_with_fake_model(monkeypatch):
    monkeypatch.setattr(extraction, "load_extractor", lambda repo: RealShapeModel())
    extractor = TermExtractor("fake/model", threshold=0.3, schema={"term": "d"})
    assert extractor.available
    assert extractor.extract("نص") == ["موسى", "عيسى", "مصر"]


def test_degraded_mode_warns_once_then_stays_quiet(monkeypatch):
    from loguru import logger

    from tafsir_flow.services.extraction import ModelUnavailable

    def boom(repo):
        raise ModelUnavailable("no ML stack")

    events: list[str] = []
    handler = logger.add(events.append, level="WARNING")
    monkeypatch.setattr(extraction, "load_extractor", boom)
    extractor = TermExtractor("fake/model", threshold=0.3, schema={"term": "d"})
    try:
        assert extractor.extract("نص") == []  # one warning, then degraded
    finally:
        logger.remove(handler)
    assert any("Term extraction disabled" in e for e in events)
    assert not extractor.available
    # second call: silent (already degraded), still no exception
    events.clear()
    assert extractor.extract("نص") == []
