"""API tests for Enterprise-DocuMind.

The tests run fully offline. They do not need a real LLM, Qdrant server,
Redis server or embedding model. Instead they inject:

* ``FakeEmbedder`` - a small hashed bag-of-words embedder (8 dimensions).
* ``AsyncQdrantClient(":memory:")`` - an in-memory Qdrant instance.
* ``fakeredis.aioredis.FakeRedis`` - an in-memory Redis instance.
* ``LLMService`` without an API key - uses the extractive fallback.

Run from the project root::

    pytest -q
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.main import create_app
from app.services.cache import CacheService
from app.services.llm_service import EXTRACTIVE_MODEL_NAME, NOT_FOUND_ANSWER, LLMService
from app.services.vector_store import VectorStore

TEST_DIMENSION = 8

# Words ignored by the fake embedder. This makes two paraphrases that use the
# same content words ("How long is the refund window?" and "Refund window:
# how long is it?") produce the same vector, so the semantic cache can match.
_IGNORED_WORDS = frozenset(
    {"a", "an", "and", "are", "at", "do", "does", "for", "how", "in", "is", "it", "of", "on", "the", "to", "what", "when", "where", "which", "who", "why"}
)

HANDBOOK_TEXT = (
    "Refund policy: customers may request a refund within 30 days of purchase. "
    "Refunds are paid to the original payment method within five business days. "
    "A receipt is required for every refund request."
)

MARKDOWN_TEXT = (
    "# Vacation policy\n\n"
    "Employees receive 25 days of paid vacation each year. "
    "Vacation requests must be approved by a manager two weeks in advance."
)


class FakeEmbedder:
    """Deterministic 8-dimension embedder for tests."""

    model_name = "fake-embedder"
    dimension = TEST_DIMENSION

    @staticmethod
    def _embed(text: str) -> list[float]:
        vector = [0.0] * TEST_DIMENSION
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in _IGNORED_WORDS:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            vector[digest[0] % TEST_DIMENSION] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    async def close(self) -> None:
        return None


def build_settings(**overrides: object) -> Settings:
    """Test settings that never read the local .env file or real servers."""
    values: dict[str, object] = {
        "_env_file": None,
        "app_env": "test",
        "embedding_dimension": TEST_DIMENSION,
        "llm_api_key": "",
        "qdrant_url": "http://qdrant.invalid:6333",
        "redis_url": "redis://redis.invalid:6379/0",
        "retrieval_score_threshold": 0.0,
        "semantic_cache_min_query_chars": 1,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture()
def client() -> Iterator[TestClient]:
    settings = build_settings()
    embedder = FakeEmbedder()
    vector_store = VectorStore(settings, client=AsyncQdrantClient(":memory:"))
    redis_client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache = CacheService(settings, redis_client=redis_client)
    llm = LLMService(settings)

    app = create_app(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        cache=cache,
        llm=llm,
    )
    with TestClient(app) as http:
        yield http


def upload(http: TestClient, filename: str, content: bytes, media_type: str = "text/plain"):
    return http.post("/ingest", files={"file": (filename, content, media_type)})


# ------------------------------------------------------------------- health
def test_health_reports_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["qdrant"]["ok"] is True
    assert body["qdrant"]["extra"]["chunks"] == 0
    assert body["cache"]["ok"] is True
    assert body["llm"]["ok"] is True
    assert body["llm"]["extra"]["configured"] is False
    assert body["embedding"]["extra"]["dimension"] == TEST_DIMENSION
    assert "X-Request-ID" in response.headers


def test_health_uses_incoming_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "test-request-123"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "test-request-123"


# ------------------------------------------------------------------- ingest
def test_ingest_text_file(client: TestClient) -> None:
    response = upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "handbook.txt"
    assert body["file_type"] == "text"
    assert body["pages"] == 1
    assert body["chunks"] >= 1
    assert body["characters"] == len(HANDBOOK_TEXT)
    assert body["vector_size"] == TEST_DIMENSION
    assert body["embedding_model"] == "fake-embedder"
    assert body["document_id"]

    health = client.get("/health").json()
    assert health["qdrant"]["extra"]["chunks"] == body["chunks"]


def test_ingest_markdown_file(client: TestClient) -> None:
    response = upload(client, "vacation.md", MARKDOWN_TEXT.encode("utf-8"), "text/markdown")

    assert response.status_code == 201
    body = response.json()
    assert body["file_type"] == "markdown"
    assert body["chunks"] >= 1


def test_reupload_same_file_is_idempotent(client: TestClient) -> None:
    first = upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    assert first.status_code == 201

    second = upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    assert second.status_code == 201
    assert second.json()["document_id"] == first.json()["document_id"]

    health = client.get("/health").json()
    assert health["qdrant"]["extra"]["chunks"] == first.json()["chunks"]


def test_ingest_changed_file_creates_new_document(client: TestClient) -> None:
    first = upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    assert first.status_code == 201

    longer_text = HANDBOOK_TEXT + "\n\n" + "Extra paragraph. " * 80
    second = upload(client, "handbook.txt", longer_text.encode("utf-8"))
    assert second.status_code == 201
    assert second.json()["document_id"] != first.json()["document_id"]
    assert second.json()["chunks"] > 1

    health = client.get("/health").json()
    assert health["qdrant"]["extra"]["chunks"] == (
        first.json()["chunks"] + second.json()["chunks"]
    )


def test_ingest_rejects_unsupported_extension(client: TestClient) -> None:
    response = upload(client, "malware.exe", b"binary content")

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_ingest_rejects_empty_file(client: TestClient) -> None:
    response = upload(client, "empty.txt", b"")

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_ingest_strips_client_path(client: TestClient) -> None:
    response = upload(client, "../../etc/passwd.txt", HANDBOOK_TEXT.encode("utf-8"))

    assert response.status_code == 201
    assert response.json()["filename"] == "passwd.txt"


# -------------------------------------------------------------------- query
def test_query_returns_answer_with_citations(client: TestClient) -> None:
    upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))

    response = client.post(
        "/query", json={"question": "How many days does a refund request have?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"], "expected at least one citation"
    citation = body["citations"][0]
    assert citation["index"] == 1
    assert citation["filename"] == "handbook.txt"
    assert citation["text"]
    assert body["retrieved_chunks"]
    assert body["used_fallback"] is True
    assert body["model"] == EXTRACTIVE_MODEL_NAME
    assert body["usage"]["total_tokens"] == 0
    assert body["cache_hit"] is False
    assert body["cache_hit_type"] == "miss"
    assert body["cache_similarity"] is None
    assert body["hybrid_search"] is True
    assert body["latency_ms"] >= 0


def test_query_exact_cache_hit(client: TestClient) -> None:
    upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    first = client.post("/query", json={"question": "What is the refund policy?"})
    assert first.status_code == 200
    assert first.json()["cache_hit"] is False

    # Different case and spacing hit the same normalised exact-cache key.
    second = client.post(
        "/query", json={"question": "  WHAT is the   refund policy?  "}
    )

    assert second.status_code == 200
    body = second.json()
    assert body["cache_hit"] is True
    assert body["cache_hit_type"] == "exact"
    assert body["answer"] == first.json()["answer"]
    assert body["citations"] == first.json()["citations"]
    assert body["usage"]["total_tokens"] == 0


def test_query_semantic_cache_hit(client: TestClient) -> None:
    upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    first = client.post("/query", json={"question": "How long is the refund window?"})
    assert first.status_code == 200
    assert first.json()["cache_hit"] is False

    # The fake embedder gives both questions the same vector, so the second
    # question is a semantic hit (not an exact hit).
    second = client.post("/query", json={"question": "Refund window: how long is it?"})

    assert second.status_code == 200
    body = second.json()
    assert body["cache_hit"] is True
    assert body["cache_hit_type"] == "semantic"
    assert body["cache_similarity"] is not None
    assert body["cache_similarity"] >= 0.95
    assert body["answer"] == first.json()["answer"]


def test_query_use_cache_false_bypasses_cache(client: TestClient) -> None:
    upload(client, "handbook.txt", HANDBOOK_TEXT.encode("utf-8"))
    first = client.post("/query", json={"question": "What is the refund policy?"})
    assert first.status_code == 200

    second = client.post(
        "/query", json={"question": "What is the refund policy?", "use_cache": False}
    )

    assert second.status_code == 200
    body = second.json()
    assert body["cache_hit"] is False
    assert body["cache_hit_type"] == "miss"


def test_query_not_found_without_documents(client: TestClient) -> None:
    response = client.post("/query", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NOT_FOUND_ANSWER
    assert body["citations"] == []
    assert body["retrieved_chunks"] == []
    assert body["used_fallback"] is False


def test_query_rejects_blank_question(client: TestClient) -> None:
    response = client.post("/query", json={"question": "   "})

    assert response.status_code == 422


def test_query_rejects_missing_question(client: TestClient) -> None:
    response = client.post("/query", json={})

    assert response.status_code == 422


def test_query_rejects_unknown_field(client: TestClient) -> None:
    response = client.post(
        "/query", json={"question": "What is the refund policy?", "temperature": 2}
    )

    assert response.status_code == 422


def test_query_rejects_too_long_question(client: TestClient) -> None:
    response = client.post("/query", json={"question": "x" * 2001})

    assert response.status_code == 422
    assert "longer than" in response.json()["detail"]


def test_query_validates_top_k(client: TestClient) -> None:
    response = client.post(
        "/query", json={"question": "What is the refund policy?", "top_k": 0}
    )

    assert response.status_code == 422
