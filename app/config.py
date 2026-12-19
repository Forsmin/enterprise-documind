"""Application settings for Enterprise-DocuMind.

All configuration comes from environment variables, optionally loaded from a
local ``.env`` file. See ``.env.example`` for every variable with comments.

Usage::

    from app.config import get_settings

    settings = get_settings()
    print(settings.collection_name)

``get_settings`` is cached, so the ``.env`` file is read only once per process.
Call ``get_settings.cache_clear()`` in tests after changing the environment.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
AppEnv = Literal["development", "staging", "production", "test"]
EmbeddingProvider = Literal["local", "openai"]

# Known embedding model dimensions. The dimension must match the Qdrant
# collection, so we derive it from the model name when no override is given.
_OPENAI_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
_LOCAL_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "all-minilm-l6-v2": 384,
    "all-minilm-l6-v2-v2": 384,
    "all-mpnet-base-v2": 768,
    "multi-qa-minilm-l6-cos-v1": 384,
    "bge-small-en-v1.5": 384,
    "bge-base-en-v1.5": 768,
    "bge-large-en-v1.5": 1024,
    "e5-small-v2": 384,
    "e5-base-v2": 768,
    "e5-large-v2": 1024,
}


class Settings(BaseSettings):
    """Typed application settings. Every field has a safe local default."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ app
    app_name: str = "Enterprise-DocuMind"
    app_version: str = "1.0.0"
    app_env: AppEnv = "development"
    log_level: LogLevel = "INFO"
    log_json: bool = True
    cors_origins: str = "*"
    max_query_chars: int = Field(default=2000, ge=1, le=20_000)

    # ------------------------------------------------------------------ LLM
    # Any OpenAI-compatible endpoint works (OpenAI, Groq, OpenRouter, vLLM...).
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY"),
    )
    llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "OPENAI_BASE_URL"),
    )
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=700, ge=16, le=32_000)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_context_chars: int = Field(default=8000, ge=500, le=100_000)

    # ----------------------------------------------------------- embeddings
    embedding_provider: EmbeddingProvider = "local"
    local_embedding_model: str = "all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int | None = Field(default=None, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # --------------------------------------------------------------- Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "documind_chunks"
    qdrant_timeout_seconds: float = Field(default=30.0, gt=0)
    upsert_batch_size: int = Field(default=64, ge=1, le=512)

    # ---------------------------------------------------------------- Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = Field(default=2.0, gt=0)

    # ------------------------------------------------------------ retrieval
    hybrid_search_enabled: bool = True
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_score_threshold: float = Field(default=0.25, ge=-1.0, le=1.0)
    hybrid_candidate_limit: int = Field(default=20, ge=1, le=200)

    # ---------------------------------------------------------------- cache
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    semantic_cache_max_entries: int = Field(default=200, ge=1, le=10_000)
    semantic_cache_min_query_chars: int = Field(default=12, ge=0)

    # ------------------------------------------------------------ ingestion
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0)
    max_upload_mb: float = Field(default=20.0, gt=0, le=500)
    allowed_extensions: str = ".pdf,.md,.markdown,.txt"

    # ------------------------------------------------------------ validators
    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("app_env", mode="before")
    @classmethod
    def _lower_app_env(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator("llm_base_url")
    @classmethod
    def _strip_base_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("embedding_dimension", mode="before")
    @classmethod
    def _empty_dimension_is_none(cls, value: object) -> object:
        # `.env` files often carry `EMBEDDING_DIMENSION=` for an unset value.
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.embedding_provider == "openai" and not self.llm_api_key:
            raise ValueError("EMBEDDING_PROVIDER=openai requires LLM_API_KEY to be set.")
        # Resolve the collection name once so an unknown model fails at startup.
        _ = self.vector_size
        return self

    # ------------------------------------------------------------- computed
    @property
    def vector_size(self) -> int:
        """Vector dimension used for dense embeddings and the Qdrant collection."""
        if self.embedding_dimension is not None:
            return self.embedding_dimension

        if self.embedding_provider == "openai":
            model = self.openai_embedding_model.lower()
            if model in _OPENAI_EMBEDDING_DIMENSIONS:
                return _OPENAI_EMBEDDING_DIMENSIONS[model]
            raise ValueError(
                f"Unknown OpenAI embedding model '{self.openai_embedding_model}'. "
                "Set EMBEDDING_DIMENSION to its vector size."
            )

        model = self.local_embedding_model.lower().rstrip("/").split("/")[-1]
        if model in _LOCAL_EMBEDDING_DIMENSIONS:
            return _LOCAL_EMBEDDING_DIMENSIONS[model]
        raise ValueError(
            f"Unknown local embedding model '{self.local_embedding_model}'. "
            "Set EMBEDDING_DIMENSION to its vector size."
        )

    @property
    def collection_name(self) -> str:
        """Qdrant collection name, suffixed with provider and dimension.

        Switching embedding providers never mixes vectors of different sizes
        in one collection.
        """
        return f"{self.qdrant_collection}_{self.embedding_provider}_{self.vector_size}"

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS origins parsed from the comma-separated setting."""
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return origins or ["*"]

    @property
    def allowed_extension_set(self) -> set[str]:
        """Allowed upload extensions in lowercase, each with a leading dot."""
        extensions: set[str] = set()
        for raw in self.allowed_extensions.split(","):
            ext = raw.strip().lower()
            if not ext:
                continue
            extensions.add(ext if ext.startswith(".") else f".{ext}")
        return extensions or {".pdf", ".txt", ".md"}

    @property
    def llm_configured(self) -> bool:
        """True when an API key is present, so remote LLM calls are possible."""
        return bool(self.llm_api_key.strip())

    @property
    def max_upload_bytes(self) -> int:
        """Upload limit in bytes."""
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
