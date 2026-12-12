"""All four prompts render with StrictUndefined — missing vars must fail."""

import pytest


def glossary():
    return {"موسى": "Moses", "الفرعون": "Pharaoh"}


def entry():
    return {"context_ref": "2:255", "verses": "2:255: اللهُ لَا إِلَٰهَ إِلَّا هُوَ"}


def chunk():
    return {"text": "قال المفسرون عن آية الكرسي.", "translation": "The exegetes said..."}


def test_translator_prompt_renders(prompts, profile):
    text, spec = prompts.render(
        "translator", profile=profile, glossary=glossary(), entry=entry(), chunk=chunk()
    )
    assert "Moses" in text and "2:255" in text and spec.model == "translator"


def test_critic_prompt_renders(prompts, profile):
    text, spec = prompts.render(
        "critic", profile=profile, glossary=glossary(), entry=entry(), chunk=chunk()
    )
    assert spec.response_model_name == "Critique"
    assert "arabic_source" in text


def test_reviewer_prompt_renders_with_problems(prompts, profile):
    problems = [
        {
            "severity": "major", "kind": "terminology",
            "quote": "Firon", "explanation": "should be Pharaoh", "suggestion": "",
        }
    ]
    text, spec = prompts.render(
        "reviewer", profile=profile, glossary=glossary(), entry=entry(),
        chunk=chunk(), problems=problems,
    )
    assert "[major] terminology" in text and spec.response_model_name is None


def test_glossary_prompt_renders(prompts, profile):
    text, spec = prompts.render(
        "glossary", profile=profile, context_ref="2:255",
        known={"موسى": "Moses"}, text="قال موسى لقومه.",
    )
    assert spec.response_model_name == "Glossary" and spec.model == "glossary"
    assert "موسى -> Moses" in text and "قال موسى لقومه." in text


def test_glossary_prompt_without_known_terms(prompts, profile):
    text, _ = prompts.render(
        "glossary", profile=profile, context_ref="2:255", known={}, text="نص",
    )
    assert "- (none)" in text


def test_missing_variable_is_a_hard_error(prompts, profile):
    from jinja2 import UndefinedError

    with pytest.raises(UndefinedError):
        prompts.render("translator", profile=profile)  # glossary/entry/chunk missing
