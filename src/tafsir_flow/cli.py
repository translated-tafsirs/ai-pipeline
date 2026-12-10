"""CLI entry point.

    tafsir-flow run                          # uses config/pipeline.yaml defaults
    tafsir-flow run --dry-run                # no API keys needed: echo LLM
    tafsir-flow run --profile en --tafsir data/my_tafsir.json --script quran.json
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from tafsir_flow.chunking import SmartChunker
from tafsir_flow.flow import build_flow
from tafsir_flow.llm import LLMService
from tafsir_flow.logging_setup import setup_logging
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.settings import TafsirFlowSettings, load_profile


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tafsir-flow",
        description="Pocket Flow pipeline for tafsir translation (QUL in, QUL out).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the translation pipeline")
    run.add_argument("--config", default="config/pipeline.yaml", help="pipeline.yaml path")
    run.add_argument("--tafsir", help="override: QUL tafsir JSON path")
    run.add_argument("--script", help="override: QUL Quran script JSON path")
    run.add_argument("--source-name", help="override: tafsir source name (default: file stem)")
    run.add_argument("--profile", default="en", help="language profile code (profiles/<code>.yaml)")
    run.add_argument("--out-name", help="override: translated source name for export")
    run.add_argument("--max-iter", type=int, help="override: review loop cap")
    run.add_argument("--llm-config", help="override: LiteLLM config/llm.yaml path")
    run.add_argument("--cache", action="store_true", help="disk-cache LLM completions")
    run.add_argument("--dry-run", action="store_true", help="echo LLM stub: no API calls")
    run.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose)
    load_dotenv()

    settings = TafsirFlowSettings.load(args.config)
    if args.tafsir:
        settings.loader.tafsir_path = Path(args.tafsir)
    if args.script:
        settings.loader.script_path = Path(args.script)
    if args.source_name:
        settings.loader.source_name = args.source_name
    if args.out_name:
        settings.output.translated_source_name = args.out_name
    if args.max_iter:
        settings.review.max_iterations = args.max_iter
    if args.llm_config:
        settings.llm.config_path = Path(args.llm_config)
    if args.cache:
        settings.llm.cache = True

    profile = load_profile(settings.profiles_dir, args.profile)
    llm = LLMService(
        config_path=settings.llm.config_path,
        cache=settings.llm.cache,
        cache_dir=settings.llm.cache_dir,
        echo=args.dry_run,
    )
    prompts = PromptLibrary(settings.prompts_dir)
    chunker = SmartChunker(settings.chunker)

    shared = {
        "profile": profile,
        "profile_code": args.profile,
        "iter": 0,
        "echo": args.dry_run,
    }
    flow = build_flow(settings, llm=llm, prompts=prompts, chunker=chunker)
    asyncio.run(flow.run_async(shared))

    outputs = shared.get("outputs") or {}
    for path in outputs.values():
        logger.info("Output: {}", path)
    logger.info(
        "Run summary: {} passage(s), {} chunk(s), {} glossary term(s), {} iteration(s)",
        len(shared.get("passages") or []),
        len(shared.get("chunks") or []),
        len(shared.get("glossary") or {}),
        shared.get("iter", 0),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
