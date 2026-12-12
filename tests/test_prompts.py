"""All four prompts render with StrictUndefined — missing vars must fail."""

import pytest


def glossary():
    return {"موسى": "Moses", "الفرعون": "Pharaoh"}


def entry():
    return {"context_ref": "2:255", "verses": "2:255: اللهُ لَا إِلَٰهَ إِلَّا هُوَ"}


def chunk():
    return {"text": "قال المفسرون عن آية الكرسي.", "translation": "The exegetes said..."}


def test_translator_prompt_renders(prompts, profile, source):
    text, spec = prompts.render(
        "translator", profile=profile, source=source,
        glossary=glossary(), entry=entry(), chunk=chunk(),
    )
    assert "Moses" in text and "2:255" in text and spec.model == "translator"


def test_critic_prompt_renders(prompts, profile, source):
    text, spec = prompts.render(
        "critic", profile=profile, source=source, glossary=glossary(), entry=entry(), chunk=chunk()
    )
    assert spec.response_model_name == "Critique"
    assert "arabic_source" in text


def test_reviewer_prompt_renders_with_problems(prompts, profile, source):
    problems = [
        {
            "severity": "major", "kind": "terminology",
            "quote": "Firon", "explanation": "should be Pharaoh", "suggestion": "",
        }
    ]
    text, spec = prompts.render(
        "reviewer", profile=profile, source=source, glossary=glossary(), entry=entry(),
        chunk=chunk(), problems=problems,
    )
    assert "[major] terminology" in text and spec.response_model_name is None


def test_glossary_prompt_renders(prompts, profile, source):
    text, spec = prompts.render(
        "glossary", profile=profile, source=source, context_ref="2:255",
        known=["موسى"], text="قال موسى لقومه.",
    )
    assert spec.response_model_name == "FoundTerms" and spec.model == "glossary"
    assert "  - موسى" in text and "قال موسى لقومه." in text
    assert "Moses" not in text  # finding only: translations are decided later


def test_glossary_decide_prompt_shows_each_term_with_its_places(prompts, profile, source):
    terms = [{"arabic": "باب", "count": 2, "places": ["باب ما جاء في", "فهو من باب الملك"]}]
    text, spec = prompts.render("glossary_decide", profile=profile, source=source, terms=terms)
    assert spec.response_model_name == "TermDecisions" and spec.model == "glossary"
    assert '<term arabic="باب" occurs="2">' in text
    assert "- فهو من باب الملك" in text and "English" in text


def test_glossary_prompt_without_known_terms(prompts, profile, source):
    text, _ = prompts.render(
        "glossary", profile=profile, source=source, context_ref="2:255", known={}, text="نص",
    )
    assert "already in the glossary" not in text


def test_missing_variable_is_a_hard_error(prompts, profile, source):
    from jinja2 import UndefinedError

    with pytest.raises(UndefinedError):
        prompts.render("translator", profile=profile, source=source)  # glossary/entry/chunk missing


def test_source_profile_reaches_translator_critic_reviewer(prompts, profile, source):
    common = {"profile": profile, "source": source}
    rendered = {
        "translator": prompts.render(
            "translator", glossary={}, entry=entry(), chunk=chunk(), **common
        )[0],
        "critic": prompts.render("critic", glossary={}, entry=entry(), chunk=chunk(), **common)[0],
        "reviewer": prompts.render(
            "reviewer", glossary={}, entry=entry(), chunk=chunk(), problems=[], **common
        )[0],
    }
    for name, text in rendered.items():
        assert source["name"] in text, name
    for name in ("translator", "critic", "reviewer"):
        assert "والصواب" in rendered[name] and "﴿...﴾" in rendered[name], name


def test_unknown_source_profile_fails_clearly(tmp_path):
    from tafsir_flow.settings import load_source_profile

    with pytest.raises(FileNotFoundError, match="nope"):
        load_source_profile(tmp_path, "nope")
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "thin.yaml").write_text("name: thin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="notes"):
        load_source_profile(tmp_path, "thin")


def test_critic_is_not_shown_the_glossary(prompts, profile, source):
    text, _ = prompts.render(
        "critic", profile=profile, source=source, glossary=glossary(), entry=entry(), chunk=chunk()
    )
    assert "Moses" not in text and "checked separately" in text
