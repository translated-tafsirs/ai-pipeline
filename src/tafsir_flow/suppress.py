"""Quiet the noisy third-party stack (transformers/torch/tokenizers/HTTP) in one place.

Import `suppress_library_noise` and call it BEFORE importing gliner or wtpsplit
(both `gliner_runtime` and `chunking` do this for you).
"""

from __future__ import annotations

import logging
import os
import warnings

# Environment switches must be set before transformers/tokenizers import.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def suppress_library_noise() -> None:
    """Silence FutureWarnings, HF/torch user warnings, and chatty loggers."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"transformers|torch|torchvision|huggingface_hub|pydantic|urllib3|gliner|wtpsplit",
    )
    # huggingface_hub's legacy resume_download / use_fast nag messages
    warnings.filterwarnings("ignore", message=r".*resume_download.*")
    warnings.filterwarnings("ignore", message=r".*use_fast.*")
    warnings.filterwarnings("ignore", message=r".*`clean_up_tokenization_spaces`.*")

    for name in (
        "transformers",
        "torch",
        "torchvision",
        "huggingface_hub",
        "httpx",
        "openai",
        "LiteLLM",
        "LiteLLM Router",
        "LiteLLM Proxy",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)

    try:  # transformers' own verbosity channel
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_default_handler()
    except ImportError:
        pass
