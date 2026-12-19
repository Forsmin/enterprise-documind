"""Redis query cache: exact matches and semantic (paraphrase) matches.

Two layers share one Redis instance:

* **Exact cache** - key = hash of the normalised question and a scope string.
  One ``GET``, very fast.
* **Semantic cache** - stores the question embedding with the cached answer.
  On a miss, the question embedding is compared with the stored embeddings
  (cosine similarity) and a hit is returned when similarity >= threshold.
  The number of entries per scope is capped; the oldest entries are evicted.

Redis is optional at runtime: if it is down, every lookup is a miss and the
API keeps working. After a failure the cache pauses for a short time to avoid
waiting on timeouts for every request.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import Settings
from app.logging_config import get_logger

logger = get_logger(__name__)

CacheHitType = Literal["exact", "semantic", "miss"]

_KEY_PREFIX = "documind:cache"
_FAILURE_BACKOFF_SECONDS = 15.0


@dataclass(slots=True)
class CacheResult:
    """Result of a cache lookup."""

    hit: bool
    hit_type: CacheHitType
    payload: dict[str, Any] | None = None
    similarity: float | None = None


def _encode_embedding(vector: list[float]) -> str:
    """Pack a float vector as base64 float32 to keep Redis values small."""
    raw = np.asarray(vector, dtype=np.float32).tobytes()
    return base64.b64encode(raw).decode("ascii")


def _decode_embedding(encoded: str) -> np.ndarray:
    raw = base64.b64decode(encoded.encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


class CacheService:
    """Async Redis cache with graceful degradation."""

    def __init__(self, settings: Settings, redis_client: Redis | None = None) -> None:
        self._settings = settings
        self._enabled = settings.cache_enabled
        self._retry_after = 0.0
        if redis_client is not None:
            self._redis: Redis | None = redis_client
        elif self._enabled:
            self._redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=settings.redis_socket_timeout_seconds,
                socket_connect_timeout=settings.redis_socket_timeout_seconds,
                health_check_interval=30,
            )
        else:
            self._redis = None

    # --------------------------------------------------------------- helpers
    @staticmethod
    def normalize_question(question: str) -> str:
        """Lowercase and collapse whitespace so trivial variants share a key."""
        return " ".join(question.lower().split())

    @staticmethod
    def _scope_id(scope: str) -> str:
        return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _question_hash(normalized_question: str) -> str:
        return hashlib.sha256(normalized_question.encode("utf-8")).hexdigest()[:32]

    def _exact_key(self, scope_id: str, question_hash: str) -> str:
        return f"{_KEY_PREFIX}:exact:{scope_id}:{question_hash}"

    def _semantic_index_key(self, scope_id: str) -> str:
        return f"{_KEY_PREFIX}:semantic:{scope_id}:index"

    def _semantic_entries_key(self, scope_id: str) -> str:
        return f"{_KEY_PREFIX}:semantic:{scope_id}:entries"

    def _is_available(self) -> bool:
        return (
            self._enabled
            and self._redis is not None
            and time.monotonic() >= self._retry_after
        )

    def _use_semantic(self, normalized_question: str, query_embedding: list[float] | None) -> bool:
        return (
            self._settings.semantic_cache_enabled
            and query_embedding is not None
            and len(normalized_question) >= self._settings.semantic_cache_min_query_chars
        )

    def _handle_failure(self, exc: Exception) -> None:
        self._retry_after = time.monotonic() + _FAILURE_BACKOFF_SECONDS
        logger.warning(
            "cache_unavailable",
            extra={
                "error": str(exc),
                "backoff_seconds": _FAILURE_BACKOFF_SECONDS,
            },
        )

    # ------------------------------------------------------------- lifecycle
    async def ping(self) -> bool:
        """Return True when Redis answers."""
        if self._redis is None:
            return False
        try:
            return bool(await self._redis.ping())
        except (RedisError, OSError) as exc:
            logger.warning("cache_ping_failed", extra={"error": str(exc)})
            return False

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except (RedisError, OSError):
                pass

    # --------------------------------------------------------------- lookup
    async def lookup(
        self,
        *,
        question: str,
        scope: str,
        query_embedding: list[float] | None = None,
    ) -> CacheResult:
        """Look up a cached answer. Never raises on Redis errors."""
        if not self._is_available():
            return CacheResult(hit=False, hit_type="miss")
        assert self._redis is not None

        normalized = self.normalize_question(question)
        scope_id = self._scope_id(scope)
        question_hash = self._question_hash(normalized)

        try:
            raw = await self._redis.get(self._exact_key(scope_id, question_hash))
            if raw:
                return CacheResult(
                    hit=True, hit_type="exact", payload=json.loads(raw), similarity=1.0
                )

            if self._use_semantic(normalized, query_embedding):
                semantic = await self._lookup_semantic(
                    scope_id, normalized, query_embedding  # type: ignore[arg-type]
                )
                if semantic is not None:
                    return semantic
        except (RedisError, OSError, ValueError, TypeError) as exc:
            self._handle_failure(exc)

        return CacheResult(hit=False, hit_type="miss")

    async def _lookup_semantic(
        self, scope_id: str, normalized_question: str, query_embedding: list[float]
    ) -> CacheResult | None:
        assert self._redis is not None
        entries = await self._redis.hgetall(self._semantic_entries_key(scope_id))
        if not entries:
            return None

        query_vector = np.asarray(query_embedding, dtype=np.float32)
        best_similarity = -1.0
        best_payload: dict[str, Any] | None = None

        for raw_entry in entries.values():
            try:
                entry = json.loads(raw_entry)
                stored_vector = _decode_embedding(entry["embedding"])
            except (KeyError, ValueError, TypeError):
                continue
            if stored_vector.shape != query_vector.shape:
                continue
            similarity = _cosine_similarity(query_vector, stored_vector)
            if similarity > best_similarity:
                best_similarity = similarity
                best_payload = entry.get("payload")

        if (
            best_payload is not None
            and best_similarity >= self._settings.semantic_cache_threshold
        ):
            return CacheResult(
                hit=True,
                hit_type="semantic",
                payload=best_payload,
                similarity=round(best_similarity, 4),
            )
        return None

    # ---------------------------------------------------------------- store
    async def store(
        self,
        *,
        question: str,
        scope: str,
        payload: dict[str, Any],
        query_embedding: list[float] | None = None,
    ) -> None:
        """Store an answer in the exact cache and, when possible, the semantic cache."""
        if not self._is_available():
            return
        assert self._redis is not None

        normalized = self.normalize_question(question)
        scope_id = self._scope_id(scope)
        question_hash = self._question_hash(normalized)
        ttl = self._settings.cache_ttl_seconds

        try:
            serialized = json.dumps(payload, default=str, ensure_ascii=False)
            await self._redis.set(
                self._exact_key(scope_id, question_hash), serialized, ex=ttl
            )

            if self._use_semantic(normalized, query_embedding):
                await self._store_semantic(
                    scope_id,
                    normalized,
                    question_hash,
                    payload,
                    query_embedding,  # type: ignore[arg-type]
                    ttl,
                )
        except (RedisError, OSError, ValueError, TypeError) as exc:
            self._handle_failure(exc)

    async def _store_semantic(
        self,
        scope_id: str,
        normalized_question: str,
        question_hash: str,
        payload: dict[str, Any],
        query_embedding: list[float],
        ttl: int,
    ) -> None:
        assert self._redis is not None
        entries_key = self._semantic_entries_key(scope_id)
        index_key = self._semantic_index_key(scope_id)

        entry = json.dumps(
            {
                "question": normalized_question,
                "embedding": _encode_embedding(query_embedding),
                "payload": payload,
            },
            default=str,
            ensure_ascii=False,
        )

        pipe = self._redis.pipeline()
        pipe.hset(entries_key, question_hash, entry)
        pipe.zadd(index_key, {question_hash: time.time()})
        pipe.expire(entries_key, ttl)
        pipe.expire(index_key, ttl)
        await pipe.execute()

        # Evict the oldest entries when the scope is over its limit.
        overflow = await self._redis.zcard(index_key) - self._settings.semantic_cache_max_entries
        if overflow > 0:
            removed = await self._redis.zpopmin(index_key, overflow)
            if removed:
                await self._redis.hdel(entries_key, *[member for member, _score in removed])
