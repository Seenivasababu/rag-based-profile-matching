"""Embedding backends.

Provides a single :class:`Embedder` facade over two providers:

* ``huggingface`` – local ``sentence-transformers`` model (default, no API key).
* ``openai``      – OpenAI embedding endpoint (needs ``OPENAI_API_KEY``).

The rest of the codebase only depends on :meth:`Embedder.embed`, so switching
providers is a one-line config change.
"""
from __future__ import annotations

from typing import List

import config


class Embedder:
    """Unified embedding interface with lazy model loading."""

    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or config.EMBEDDING_PROVIDER).lower()
        self._model = None  # Lazily initialised backend handle.
        self._client = None
        self.model_name = (
            config.OPENAI_EMBEDDING_MODEL
            if self.provider == "openai"
            else config.HF_EMBEDDING_MODEL
        )

    # ------------------------------------------------------------------ #
    # Lazy loaders
    # ------------------------------------------------------------------ #
    def _load_hf(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(config.HF_EMBEDDING_MODEL)
        return self._model

    def _load_openai(self):
        if self._client is None:
            from openai import OpenAI

            if not config.OPENAI_API_KEY:
                raise RuntimeError(
                    "EMBEDDING_PROVIDER=openai but OPENAI_API_KEY is not set. "
                    "Add it to your .env file or switch to the huggingface provider."
                )
            self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        return self._client

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input string."""
        if not texts:
            return []

        if self.provider == "openai":
            client = self._load_openai()
            response = client.embeddings.create(model=self.model_name, input=texts)
            return [item.embedding for item in response.data]

        # Default: HuggingFace sentence-transformers.
        model = self._load_hf()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_one(self, text: str) -> List[float]:
        """Convenience wrapper for embedding a single string."""
        return self.embed([text])[0]
