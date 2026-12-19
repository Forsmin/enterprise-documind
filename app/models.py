"""Pydantic request and response models for the public API.

These models define the JSON contract of ``/ingest``, ``/query`` and
``/health``. They are also used by FastAPI to build the OpenAPI docs.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CacheHitType = Literal["exact", "semantic", "miss"]


# --------------------------------------------------------------------- query
class QueryRequest(BaseModel):
    """Body for ``POST /query``."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        max_length=20_000,
        description="The question to answer from the uploaded documents.",
        examples=["What is the refund policy?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Number of chunks to retrieve. Defaults to RETRIEVAL_TOP_K.",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Minimum dense similarity score. Defaults to RETRIEVAL_SCORE_THRESHOLD.",
    )
    use_cache: bool = Field(
        default=True,
        description="Set to false to bypass the Redis cache for this request.",
    )

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class CitationModel(BaseModel):
    """One source passage that supports the answer."""

    index: int = Field(description="Citation number used in the answer, starting at 1.")
    filename: str
    page: int | None = Field(default=None, description="Page number for PDFs, else null.")
    chunk_index: int
    score: float
    snippet: str = Field(description="Short preview of the passage.")
    text: str = Field(description="Full text of the retrieved chunk.")


class UsageModel(BaseModel):
    """Token usage reported by the LLM provider (zeros for cache hits)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RetrievedChunkModel(BaseModel):
    """A chunk returned by the retriever, before answer generation."""

    chunk_id: str
    filename: str
    page: int | None = None
    chunk_index: int
    score: float
    source_id: str
    file_type: str
    text: str


class QueryResponse(BaseModel):
    """Answer to ``POST /query`` with citations and diagnostics."""

    question: str
    answer: str
    citations: list[CitationModel]
    model: str
    usage: UsageModel
    latency_ms: float
    cache_hit: bool
    cache_hit_type: CacheHitType
    cache_similarity: float | None = None
    used_fallback: bool
    retrieved_chunks: list[RetrievedChunkModel]
    collection: str
    hybrid_search: bool


# -------------------------------------------------------------------- ingest
class IngestResponse(BaseModel):
    """Result of ``POST /ingest``."""

    document_id: str
    filename: str
    file_type: str
    pages: int
    chunks: int
    characters: int
    embedding_model: str
    vector_size: int
    processing_ms: float
    collection: str


# -------------------------------------------------------------------- health
class ComponentHealth(BaseModel):
    """Health of one dependency."""

    ok: bool
    detail: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Result of ``GET /health``."""

    status: Literal["ok", "degraded"]
    app: str
    version: str
    environment: str
    qdrant: ComponentHealth
    cache: ComponentHealth
    llm: ComponentHealth
    embedding: ComponentHealth


class ErrorResponse(BaseModel):
    """Error body returned for failed requests."""

    detail: str
    request_id: str | None = None
