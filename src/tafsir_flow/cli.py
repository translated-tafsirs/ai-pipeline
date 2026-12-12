"""Command-line entry point.

    tafsir-flow --dry-run                 # whole graph, offline, no keys
    tafsir-flow --profile en              # real run (needs API keys in .env)
    tafsir-flow --limit 3 --dry-run       # first 3 passages only (smoke test)
    tafsir-flow                           # resume: reuse every recorded LLM result
    tafsir-flow --fresh                   # ignore recorded results (deletes nothing)

Exit code is 0 even when problems remain (that is a *result*, not a
failure); non-zero means the pipeline itself could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from tafsir_flow.flow import run_pipeline
from tafsir_flow.llm import EchoLLM, LLMService
from tafsir_flow.prompts import PromptLibrary
from tafsir_flow.settings import TafsirFlowSettings, load_profile


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tafsir-flow",
        description="Glossary-first tafsir translation pipeline (Pocket Flow).",
    )
    parser.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    parser.add_argument("--profile", default=None,
                        help="target language, profiles/<code>.yaml (default: `profile` in yaml)")
    parser.add_argument("--dry-run", action="store_true", help="offline echo LLM, no API keys")
    parser.add_argument("--limit", type=int, default=None,
                        help="translate only the first N passages")
    parser.add_argument("--source-name", default=None, help="override the QUL tafsir source id")
    parser.add_argument("--output", type=Path, default=None, help="override the output directory")
    parser.add_argument("--output-name", default=None,
                        help="name of the translation and its files (default: "
                             "output.translated_source_name, else <source>_<language>)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore LLM results recorded by earlier runs and call the "
                             "model again (nothing is deleted; default: reuse them)")
    parser.add_argument("--no-glossary", action="store_true",
                        help="skip the glossary step's LLM calls; prompts get only the "
                             "profile's fixed terms and the existing glossary file")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="do not read or record LLM results")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else "INFO")

    settings = TafsirFlowSettings.load(args.config)
    if args.limit is not None:
        settings.loader.limit = args.limit
    if args.source_name:
        settings.loader.source_name = args.source_name
    if args.output:
        settings.output.dir = args.output.resolve()
    if args.output_name:
        settings.output.translated_source_name = args.output_name
    if args.profile:
        settings.profile = args.profile
    if args.fresh:
        settings.checkpoint.fresh = True
    if args.no_checkpoint:
        settings.checkpoint.enabled = False
    if args.no_glossary:
        settings.glossary.enabled = False

    profile = load_profile(settings.root / "profiles", settings.profile)

    llm = EchoLLM() if args.dry_run else LLMService.from_config(settings.llm.config_path)
    prompts = PromptLibrary(settings.root / "prompts")

    if args.dry_run:
        logger.warning("Dry run: echo LLM — translator copies the source, critic finds nothing")

    shared = asyncio.run(run_pipeline(settings, llm, prompts, profile))

    report = shared.get("run_report", {})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
