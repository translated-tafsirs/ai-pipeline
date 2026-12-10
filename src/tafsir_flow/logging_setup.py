"""Loguru setup: readable console output, quieted provider noise."""

from __future__ import annotations

import logging
import sys

from loguru import logger


def setup_logging(verbose: bool = False) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if verbose else "INFO",
        format=(
            "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{name}</cyan> - <level>{message}</level>"
        ),
    )
    # route stdlib logging (litellm/openai/httpx chatter) through loguru, quieter
    class _Handler:
        def write(self, message):  # noqa: D102 - stdlib sink protocol
            pass

        def flush(self):
            pass

    for noisy in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.basicConfig(level=logging.WARNING)
