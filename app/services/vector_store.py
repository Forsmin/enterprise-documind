"""Qdrant wrapper: collection setup, hybrid upsert and hybrid search.

Each chunk is stored with two named vectors:

* ``dense``  - the embedding vector (cosine distance).
* ``sparse`` - BM25-style term weights. Qdrant applies the IDF part on the
  server (``Modifier.IDF``); the client sends sublinear term frequencies.

Hybrid search runs both retrievers and merges the ranked lists with
Reciprocal Rank Fusion (RRF). If ``HYBRID_SEARCH_ENABLED=false``, only the
dense retriever runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.config import Settings
from app.logging_config import get_logger

logger = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stopword list for the lexical (BM25) retriever.
_STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been
    before being below between both but by can cannot could couldn't did didn't do does
    doesn't doing don't down during each few for from further had hadn't has hasn't have
    haven't having he her here hers herself him himself his how i if in into is isn't it
    its itself just me more most mustn't my myself no nor not of off on once only or other
    ought our ours ourselves out over own same shan't she should shouldn't so some such than
    that the their theirs them themselves then there these they this those through to too
    under until up very was wasn't we were weren't what when where which while who whom why
    with won't would wouldn't you your yours yourself yourselves
    """.split()
)


class VectorStoreError(RuntimeError):
    """Raised when Qdrant is unreachable or the collection is misconfigured."""


@dataclass(slots=True)
class ChunkRecord:
    """One chunk ready to be stored."""

    chunk_id: str
    text: str
    dense_vector: list[float]
    payload: dict[str, Any]


@dataclass(slots=True)
class RetrievedChunk:
    """One search hit returned by the vector store."""

    chunk_id: str
    text: str
    score: float
    filename: str
    page: int | None
    chunk_index: int
    source_id: str
    file_type: str

    @classmethod
    def from_point(cls, point: models.ScoredPoint) -> "RetrievedChunk":
        payload = point.payload or {}
        page = payload.get("page")
        return cls(
            chunk_id=str(point.id),
            text=str(payload.get("text", "")),
            score=float(point.score),
            filename=str(payload.get("filename", "unknown")),
            page=int(page) if page is not None else None,
            chunk_index=int(payload.get("chunk_index", 0)),
            source_id=str(payload.get("source_id", "")),
            file_type=str(payload.get("file_type", "text")),
        )


def tokenize(text: str) -> list[str]:
    """Lowercase, split into alphanumeric terms and drop stopwords."""
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _term_index(token: str) -> int:
    """Map a term to a stable unsigned 32-bit index (Qdrant requirement)."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")


def build_sparse_vector(text: str) -> models.SparseVector:
    """Build a sparse BM25-style vector from text.

    Values are sublinear term frequencies (``1 + ln(tf)``). IDF is applied by
    Qdrant because the collection uses ``Modifier.IDF``.
    """
    counts = Counter(tokenize(text))
    if not counts:
        return models.SparseVector(indices=[], values=[])
    indices: list[int] = []
    values: list[float] = []
    for token, frequency in counts.items():
        indices.append(_term_index(token))
        values.append(1.0 + math.log(frequency))
    return models.SparseVector(indices=indices, values=values)


class VectorStore:
    """Async Qdrant client wrapper for the chunk collection."""

    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None) -> None:
        self._settings = settings
        self._collection = settings.collection_name
        self._client = client or AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=settings.qdrant_timeout_seconds,
        )

    @property
    def collection_name(self) -> str:
        return self._collection

    # ------------------------------------------------------------ lifecycle
    async def ensure_collection(self, retries: int = 5, delay_seconds: float = 2.0) -> None:
        """Create the collection if needed and check the vector size.

        Retries for a short time so the API can start while Qdrant boots.
        """
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                if await self._client.collection_exists(self._collection):
                    info = await self._client.get_collection(self._collection)
                    self._verify_dimension(info)
                    return

                await self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config={
                        DENSE_VECTOR_NAME: models.VectorParams(
                            size=self._settings.vector_size,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        SPARSE_VECTOR_NAME: models.SparseVectorParams(
                            modifier=models.Modifier.IDF
                        )
                    },
                )
                # Payload index makes "delete stale chunks of a document" fast.
                await self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name="source_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                logger.info(
                    "qdrant_collection_created",
                    extra={
                        "collection": self._collection,
                        "vector_size": self._settings.vector_size,
                    },
                )
                return
            except VectorStoreError:
                raise
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "qdrant_not_ready",
                    extra={"attempt": attempt, "retries": retries, "error": str(exc)},
                )
                if attempt < retries:
                    await asyncio.sleep(delay_seconds)
        raise VectorStoreError(
            f"Qdrant is not available at {self._settings.qdrant_url}: {last_error}"
        )

    def _verify_dimension(self, info: models.CollectionInfo) -> None:
        vectors = info.config.params.vectors
        dense = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else vectors
        size = getattr(dense, "size", None)
        if size is not None and int(size) != self._settings.vector_size:
            raise VectorStoreError(
                f"Collection '{self._collection}' stores vectors of size {size}, but the "
                f"configured embedding model produces {self._settings.vector_size}. "
                "Use another QDRANT_COLLECTION name or remove the old collection."
            )

    async def close(self) -> None:
        await self._client.close()

    # --------------------------------------------------------------- writes
    async def upsert_chunks(self, records: list[ChunkRecord]) -> int:
        """Upsert chunk records in batches. Returns the number of points sent."""
        if not records:
            return 0
        batch_size = self._settings.upsert_batch_size
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            points: list[models.PointStruct] = []
            for record in batch:
                vector: dict[str, Any] = {DENSE_VECTOR_NAME: record.dense_vector}
                sparse = build_sparse_vector(record.text)
                if sparse.indices:
                    vector[SPARSE_VECTOR_NAME] = sparse
                points.append(
                    models.PointStruct(id=record.chunk_id, vector=vector, payload=record.payload)
                )
            await self._client.upsert(
                collection_name=self._collection, points=points, wait=True
            )
        return len(records)

    async def replace_document(self, source_id: str, records: list[ChunkRecord]) -> int:
        """Store the new chunks of a document and remove its stale chunks.

        New points are written first, so a failed upsert keeps the old version.
        """
        stored = await self.upsert_chunks(records)
        keep_ids = [record.chunk_id for record in records]
        stale_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source_id", match=models.MatchValue(value=source_id)
                )
            ],
            must_not=[models.HasIdCondition(has_id=keep_ids)],
        )
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=stale_filter),
            wait=True,
        )
        return stored

    # ---------------------------------------------------------------- reads
    async def search(
        self,
        dense_vector: list[float],
        query_text: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Run hybrid (or dense-only) search and return the best chunks."""
        limit = top_k or self._settings.retrieval_top_k
        threshold = (
            self._settings.retrieval_score_threshold
            if score_threshold is None
            else score_threshold
        )

        if self._settings.hybrid_search_enabled:
            candidate_limit = max(self._settings.hybrid_candidate_limit, limit)
            prefetch: list[models.Prefetch] = [
                models.Prefetch(
                    query=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=candidate_limit,
                    score_threshold=threshold,
                )
            ]
            sparse_query = build_sparse_vector(query_text)
            if sparse_query.indices:
                prefetch.append(
                    models.Prefetch(
                        query=sparse_query,
                        using=SPARSE_VECTOR_NAME,
                        limit=candidate_limit,
                    )
                )
            response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=limit,
                score_threshold=threshold,
                with_payload=True,
            )

        return [RetrievedChunk.from_point(point) for point in response.points]

    async def count(self) -> int:
        """Return the number of stored chunks."""
        result = await self._client.count(collection_name=self._collection, exact=True)
        return int(result.count)

    async def health(self) -> bool:
        """Return True when Qdrant answers and the collection exists."""
        try:
            return await self._client.collection_exists(self._collection)
        except Exception as exc:
            logger.warning("qdrant_health_check_failed", extra={"error": str(exc)})
            return False
