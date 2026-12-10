import pytest
from jinja2 import UndefinedError


def test_all_prompts_parse_with_frontmatter(prompts):
    for name in ("translator", "critic", "term_translator", "reviewer"):
        assert name in prompts
        spec = prompts.spec(name)
        assert spec.model, f"{name} must declare a logical model"
        assert spec.template is not None


def test_translator_renders_profile_glossary_and_context(prompts, english_profile):
    rendered = prompts.render(
        "translator",
        profile=english_profile,
        glossary={"التوحيد": "Divine oneness (tawhid)"},
        entry={"context_ref": "1:1-1:2", "verses": "1:1 — بِسْمِ ٱللَّهِ"},
        chunk={"text": "سورة الفاتحة...", "translation": ""},
    )
    assert "English" in rendered
    assert "Divine oneness (tawhid)" in rendered
    assert "peace and blessings be upon him" in rendered  # honorific policy
    assert "1:1-1:2" in rendered
    assert "سورة الفاتحة" in rendered
    assert "{{" not in rendered and "{%" not in rendered


def test_reviewer_renders_problems_list(prompts, english_profile):
    rendered = prompts.render(
        "reviewer",
        profile=english_profile,
        glossary={},
        entry={"context_ref": "1:3", "verses": ""},
        chunk={"text": "المصدر", "translation": "The translation"},
        problems=[
            {"severity": "major", "kind": "number", "quote": "114 -> 113",
             "explanation": "dropped", "suggestion": "restore 114"}
        ],
    )
    assert "114 -> 113" in rendered
    assert "[major] number" in rendered


def test_strict_undefined_rejects_missing_vars(prompts, english_profile):
    with pytest.raises(UndefinedError):
        prompts.render("translator", profile=english_profile)  # glossary/entry/chunk missing


def test_unknown_prompt_fails_loudly(prompts):
    with pytest.raises(KeyError):
        prompts.spec("does_not_exist")
