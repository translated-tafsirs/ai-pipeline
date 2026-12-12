"""The demo setup: Claude config, Turkish profile, structured-output modes."""

from __future__ import annotations

from pathlib import Path

import pytest

from tafsir_flow.llm import LLMService, structured_modes
from tafsir_flow.settings import TafsirFlowSettings, load_profile

ROOT = Path(__file__).resolve().parents[1]

NAMES = ["translator", "critic", "glossary"]


def test_structured_mode_defaults_to_tools():
    assert structured_modes(None, NAMES) == dict.fromkeys(NAMES, "tools")


def test_structured_mode_for_all_or_per_model():
    assert structured_modes("json", NAMES) == dict.fromkeys(NAMES, "json")
    assert structured_modes({"default": "tools", "critic": "json"}, NAMES) == {
        "translator": "tools", "critic": "json", "glossary": "tools",
    }


def test_unknown_structured_mode_is_an_error():
    with pytest.raises(ValueError, match="structured_mode"):
        structured_modes("xml", NAMES)


def test_claude_config_builds_without_network(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder")  # nothing is called
    service = LLMService.from_config(ROOT / "config" / "llm-claude.yaml")
    assert service.model_id("translator") == "anthropic/claude-haiku-5-5"
    assert set(service._mode.values()) == {"tools"}


def test_demo_config_points_at_ibn_abi_zamanin_and_claude():
    cfg = TafsirFlowSettings.load(ROOT / "config" / "demo.yaml", root=ROOT)
    assert cfg.loader.tafsir_path.name == "tafsir-ibn-abi-zamanin.json"
    assert cfg.loader.tafsir_path.exists()
    assert cfg.llm.config_path.name == "llm-claude.yaml"


def test_turkish_profile_loads_and_renders_every_prompt(prompts, source):
    tr = load_profile(ROOT / "profiles", "tr")
    assert tr["code"] == "tr" and tr["honorifics"]["ﷺ"] == "(s.a.v.)"
    entry = {"context_ref": "15:87", "verses": "15:87: وَلَقَدْ آتَيْنَاكَ سَبْعًا"}
    chunk = {"text": "قال ابن عباس.", "translation": "İbn Abbas dedi."}
    for name, extra in [
        ("translator", {"glossary": {}, "entry": entry, "chunk": chunk}),
        ("critic", {"glossary": {}, "entry": entry, "chunk": chunk}),
        ("reviewer", {"glossary": {}, "entry": entry, "chunk": chunk, "problems": []}),
        ("glossary_decide", {"terms": [{"arabic": "ابن عباس", "count": 1,
                                        "places": ["قال ابن عباس"]}]}),
    ]:
        text, _ = prompts.render(name, profile=tr, source=source, **extra)
        assert "Turkish" in text
