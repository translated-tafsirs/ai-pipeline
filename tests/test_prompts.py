"""All four prompts render with StrictUndefined — missing vars must fail."""

import pytest

from tafsir_flow.schemas import TermCandidate, TermCandidates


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


def test_term_translator_prompt_renders(prompts, profile):
    terms = TermCandidates(context_ref="2:255", candidates=[TermCandidate(term="موسى", count=2)])
    text, spec = prompts.render("term_translator", profile=profile, terms=terms)
    assert "موسى (2 occurrences)" in text and spec.response_model_name == "Glossary"


def test_missing_variable_is_a_hard_error(prompts, profile):
    from jinja2 import UndefinedError

    with pytest.raises(UndefinedError):
        prompts.render("translator", profile=profile)  # glossary/entry/chunk missing
