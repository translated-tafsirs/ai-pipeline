"""Term extraction service: span flattening, counting, degraded mode."""

import pytest

from tafsir_flow.services import extraction
from tafsir_flow.services.extraction import TermExtractor, _spans, count_terms


class FakeModel:
    """extract_entities returning all three known match shapes."""

    def extract_entities(self, text, entity_types, threshold=0.5, **kwargs):
        return {
            "person": ["موسى", ("عيسى", 0.93)],       # str + tuple(text, score)
            "place": [{"text": "مصر", "score": 0.8}],  # dict
            "book": [],
        }


def test_spans_handles_str_tuple_and_dict_matches():
    spans = _spans(FakeModel().extract_entities("x", ["person"]))
    assert spans == ["موسى", "عيسى", "مصر"]


def test_spans_of_empty_result():
    assert _spans({}) == []


def test_count_terms_ranks_by_frequency_then_name():
    ranked = count_terms(["ب", "أ", "ب", "ج", "ب"], max_terms=10)
    assert [(t.term, t.count) for t in ranked] == [("ب", 3), ("أ", 1), ("ج", 1)]


def test_count_terms_caps_at_max_terms():
    ranked = count_terms([f"t{i}" for i in range(30)], max_terms=5)
    assert len(ranked) == 5


def test_extract_with_fake_model(monkeypatch):
    monkeypatch.setattr(extraction, "load_extractor", lambda repo: FakeModel())
    extractor = TermExtractor("fake/model", threshold=0.4, schema={"person": "d"})
    assert extractor.available
    assert extractor.extract("نص") == ["موسى", "عيسى", "مصر"]


def test_degraded_mode_warns_once_then_stays_quiet(monkeypatch):
    from tafsir_flow.services.extraction import ModelUnavailable

    def boom(repo):
        raise ModelUnavailable("no ML stack")

    monkeypatch.setattr(extraction, "load_extractor", boom)
    extractor = TermExtractor("fake/model", threshold=0.4, schema={"person": "d"})
    with pytest.warns(UserWarning):
        assert extractor.extract("نص") == []
    assert not extractor.available
    # second call: no warning (already degraded), still no exception
    assert extractor.extract("نص") == []
