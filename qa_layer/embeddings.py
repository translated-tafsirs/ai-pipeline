from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class EmbeddingBackend(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        ...


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0))

        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class LiteLLMBackend(EmbeddingBackend):
    def __init__(self, model_name: str, router: Any = None):
        self.model_name = model_name
        self.router = router

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0))

        import litellm

        embedding_fn = self.router.embedding if self.router is not None else litellm.embedding
        response = embedding_fn(
            model=self.model_name,
            input=texts,
        )

        vectors = [item["embedding"] for item in response.data]
        array = np.asarray(vectors, dtype=np.float32)

        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0

        return array / norms


def build_embedding_backend(
    backend: str,
    model: str,
    *,
    router: Any = None,
) -> EmbeddingBackend:
    if backend == "sentence_transformers":
        return SentenceTransformerBackend(model)

    if backend == "litellm":
        return LiteLLMBackend(model, router=router)

    raise ValueError(f"Unknown embedding backend: {backend}")
