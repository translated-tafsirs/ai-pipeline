"""Run options: output name, profile from yaml, truncated replies."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tafsir_flow.cli import main
from tafsir_flow.flow import run_pipeline
from tafsir_flow.services.llm import LLMService, TruncatedResponse
from tafsir_flow.services.prompts import PromptSpec
from tafsir_flow.settings import TafsirFlowSettings
from tafsir_flow.store import Store

ROOT = Path(__file__).resolve().parents[1]


def test_default_name_is_source_and_language(settings, echo_llm, prompts, profile):
    settings.output.translated_source_name = None
    shared = asyncio.run(run_pipeline(settings, echo_llm, prompts, profile))
    expected = f"{shared[Store.SOURCE_NAME]}_en"
    report = shared[Store.RUN_REPORT]
    assert report["translated_source_name"] == expected
    assert Path(report["output_file"]).name == f"{expected}.json"
    assert Path(report["review_file"]).name == f"{expected}_review.json"


def test_cli_output_name_and_profile_from_yaml(tmp_path, capsys):
    out = tmp_path / "out"
    code = main([
        "--config", str(ROOT / "config" / "pipeline.yaml"), "--dry-run", "--limit", "1",
        "--output", str(out), "--output-name", "my_translation",
    ])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["translated_source_name"] == "my_translation"
    assert (out / "my_translation.json").exists()
    assert (out / "glossary" / "en.json").exists()  # profile "en" came from the yaml


def test_profile_is_read_from_yaml():
    settings = TafsirFlowSettings.load(ROOT / "config" / "pipeline.yaml")
    assert settings.profile == "en"
    assert settings.output.translated_source_name is None


def _fake_reply(text: str, finish_reason: str):
    choice = SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=text))

    async def acompletion(**_):
        return SimpleNamespace(choices=[choice])

    llm = LLMService(echo=True)
    llm.echo = False
    llm._router = SimpleNamespace(acompletion=acompletion)
    return llm


SPEC = PromptSpec(name="reviewer", model="translator", temperature=0.1, response_model_name=None)


def test_cut_off_reply_is_an_error():
    llm = _fake_reply("The translation stops in the mid", "length")
    with pytest.raises(TruncatedResponse, match="max_tokens"):
        asyncio.run(llm.complete(SPEC, "prompt"))


def test_complete_reply_is_returned():
    llm = _fake_reply("Full translation.", "stop")
    assert asyncio.run(llm.complete(SPEC, "prompt")) == "Full translation."
