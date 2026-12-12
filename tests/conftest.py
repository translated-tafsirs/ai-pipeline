"""Shared fixtures. Tests run fully offline: echo LLM, chonkie chunker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tafsir_flow.chunking import DocumentChunker
from tafsir_flow.llm import EchoLLM
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.settings import (
    ChunkerConfig,
    TafsirFlowSettings,
    load_profile,
    load_source_profile,
)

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
def echo_llm() -> EchoLLM:
    return EchoLLM()


@pytest.fixture
def prompts() -> PromptLibrary:
    return PromptLibrary(ROOT / "prompts")


@pytest.fixture
def profile() -> dict:
    """The English profile without its fixed renderings, so tests of the
    pipeline's mechanics do not depend on which terms en.yaml fixes."""
    return load_profile(ROOT / "profiles", "en") | {"fixed": {}}


@pytest.fixture
def source() -> dict:
    return load_source_profile(ROOT / "profiles", "classical-arabic")


@pytest.fixture
def chunker() -> DocumentChunker:
    return DocumentChunker(ChunkerConfig(chunk_chars=900, min_chars=24))
