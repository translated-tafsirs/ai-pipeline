"""Shared fixtures. Tests run fully offline: echo LLM, chonkie chunker
(or deterministic character fallback), GLiNER2 in degraded mode."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tafsir_flow.services.chunking import DocumentChunker
from tafsir_flow.services.llm import LLMService
from tafsir_flow.services.prompts import PromptLibrary
from tafsir_flow.settings import ChunkerConfig, TafsirFlowSettings, load_profile

ROOT = Path(__file__).resolve().parents[1]


def load_qul_tafsir_module():
    """Load the vendored QUL utility standalone (no package import needed)."""
    spec = importlib.util.spec_from_file_location(
        "qul_tafsir_test", ROOT / "src" / "tafsir_flow" / "qul_tafsir.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def qul():
    return load_qul_tafsir_module()


@pytest.fixture
def settings(tmp_path) -> TafsirFlowSettings:
    cfg = TafsirFlowSettings.load(ROOT / "config" / "pipeline.yaml", root=ROOT)
    cfg.output.dir = tmp_path / "output"
    cfg.output.translated_source_name = "sample_tafsir_test_en"
    return cfg


@pytest.fixture
def echo_llm() -> LLMService:
    return LLMService(echo=True)


@pytest.fixture
def prompts() -> PromptLibrary:
    return PromptLibrary(ROOT / "prompts")


@pytest.fixture
def profile() -> dict:
    return load_profile(ROOT / "profiles", "en")



@pytest.fixture
def chunker() -> DocumentChunker:
    # the real engine (chonkie) is a plain dependency — no torch needed
    return DocumentChunker(ChunkerConfig(engine="chonkie", chunk_chars=900, min_chars=24))
