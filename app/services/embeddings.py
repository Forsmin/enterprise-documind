"""Embedding providers shared by ingestion, retrieval and the semantic cache.

Two providers are supported:

* ``local``  - ``sentence-transformers`` on CPU. No API key, no cost.
* ``openai`` - any OpenAI-compatible ``/embeddings`` endpoint (OpenAI, Groq,
  OpenRouter, vLLM...). Uses ``LLM_API_KEY`` and ``LLM_BASE_URL``.

Both providers return L2-normalised vectors, so cosine similarity is a dot
product. The vector size is checked against ``Settings.vector_size`` to catch
model/collection mismatches early.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Protocol, Sequence

from app.config import Settings
from app.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when an embedding model cannot be loaded or called."""


class Embedder(Protocol):
    """Interface implemented by every embedding provider."""

    model_name: str
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        ...

    async def close(self) -> None:
        """Release model or network resources."""
        ...


def _normalise(vector: Sequence[float]) -> list[float]:
    """Return the L2-normalised vector as a plain list of floats."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [float(value) for value in vector]
    return [float(value) / norm for value in vector]


def _validate_vectors(vectors: list[list[float]], expected_count: int, dimension: int) -> None:
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"Embedding provider returned {len(vectors)} vectors for {expected_count} inputs."
        )
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingError(
                f"Embedding provider returned a vector of size {len(vector)}, "
                f"but EMBEDDING_DIMENSION resolves to {dimension}. "
                "Set EMBEDDING_DIMENSION to the model's real vector size."
            )


class LocalEmbedder:
    """CPU embeddings with ``sentence-transformers``.

    The model is loaded lazily on first use, inside a worker thread, so the
    API starts fast and never blocks the event loop.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_id = settings.local_embedding_model
        self._batch_size = settings.embedding_batch_size
        self._dimension = settings.vector_size
        self._model: Any | None = None
        self._load_lock = asyncio.Lock()

    @property
    def model_name(self) -> str:
        return f"local:{self._model_id}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load_model(self) -> Any:
        # Imported here so the API can start without loading PyTorch.
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self._model_id, device="cpu")

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                logger.info("loading_local_embedding_model", extra={"model": self._model_id})
                try:
                    model = await asyncio.to_thread(self._load_model)
                except Exception as exc:  # network, missing model, broken install
                    raise EmbeddingError(
                        f"Could not load local embedding model '{self._model_id}': {exc}"
                    ) from exc
                actual = model.get_sentence_embedding_dimension()
                if actual is not None and int(actual) != self._dimension:
                    raise EmbeddingError(
                        f"Local model '{self._model_id}' produces {actual} dimensions, "
                        f"but EMBEDDING_DIMENSION resolves to {self._dimension}."
                    )
                self._model = model
        return self._model

    def _encode(self, model: Any, texts: list[str]) -> list[list[float]]:
        matrix = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in matrix.tolist()]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = await self._ensure_model()
        try:
            vectors = await asyncio.to_thread(self._encode, model, list(texts))
        except Exception as exc:
            raise EmbeddingError(f"Local embedding failed: {exc}") from exc
        _validate_vectors(vectors, len(texts), self._dimension)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_documents([text])
        return vectors[0]

    async def close(self) -> None:
        self._model = None


class OpenAIEmbedder:
    """Embeddings from any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(self, settings: Settings) -> None:
        from openai import AsyncOpenAI

        self._model_id = settings.openai_embedding_model
        self._batch_size = settings.embedding_batch_size
        self._dimension = settings.vector_size
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @property
    def model_name(self) -> str:
        return f"openai:{self._model_id}"

    @property
    def dimension(self) -> int:
        return self._dimension

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(model=self._model_id, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [_normalise(item.embedding) for item in ordered]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                vectors.extend(await self._embed_batch(batch))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding API call failed: {exc}") from exc
        _validate_vectors(vectors, len(texts), self._dimension)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_documents([text])
        return vectors[0]

    async def close(self) -> None:
        await self._client.close()


def create_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by ``EMBEDDING_PROVIDER``."""
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings)
    return LocalEmbedder(settings)
