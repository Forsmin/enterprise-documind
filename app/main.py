"""FastAPI application for Enterprise-DocuMind.

Endpoints:

* ``POST /ingest`` - upload a PDF, Markdown or text file. The file is parsed,
  split into chunks, embedded and stored in Qdrant.
* ``POST /query``  - ask a question. The API checks the Redis cache, retrieves
  relevant chunks with hybrid search, asks the LLM and returns an answer with
  citations.
* ``GET  /health`` - status of Qdrant, Redis, the LLM and the embedder.

Run locally::

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.logging_config import configure_logging, get_logger, request_id_var
from app.models import (
    CitationModel,
    ComponentHealth,
    ErrorResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunkModel,
    UsageModel,
)
from app.services.cache import CacheService
from app.services.embeddings import Embedder, EmbeddingError, create_embedder
from app.services.ingestion import IngestionError, IngestionService
from app.services.llm_service import LLMService
from app.services.vector_store import RetrievedChunk, VectorStore, VectorStoreError

logger = get_logger(__name__)

# ---------------------------------------------------------------- type aliases
CachePayload = dict[str, object]


def _cache_scope(
    settings: Settings,
    collection: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
    hybrid: bool,
) -> str:
    """Cache scope: answers are only shared when every setting matches."""
    return (
        f"collection={collection}|llm={llm_model}|top_k={top_k}"
        f"|threshold={score_threshold:g}|hybrid={int(hybrid)}"
    )


def _chunk_to_dict(chunk: RetrievedChunk) -> dict[str, object]:
    return {
        "chunk_id": chunk.chunk_id,
        "filename": chunk.filename,
        "page": chunk.page,
        "chunk_index": chunk.chunk_index,
        "score": round(chunk.score, 4),
        "source_id": chunk.source_id,
        "file_type": chunk.file_type,
        "text": chunk.text,
    }


async def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in small pieces and stop when it is too large."""
    parts: list[bytes] = []
    total = 0
    while True:
        piece = await upload.read(1024 * 1024)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"The file is larger than the {max_bytes} byte limit.",
            )
        parts.append(piece)
    return b"".join(parts)


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    cache: CacheService | None = None,
    llm: LLMService | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Services can be injected (for tests). When they are omitted, the lifespan
    creates real services from the settings.
    """
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(app_settings.log_level, app_settings.log_json)

        owns_embedder = embedder is None
        owns_vector_store = vector_store is None
        owns_cache = cache is None
        owns_llm = llm is None

        run_embedder = embedder or create_embedder(app_settings)
        run_vector_store = vector_store or VectorStore(app_settings)
        run_cache = cache or CacheService(app_settings)
        run_llm = llm or LLMService(app_settings)

        try:
            await run_vector_store.ensure_collection()
        except VectorStoreError as exc:
            # The API still starts so /health can report the problem.
            logger.warning("startup_qdrant_unavailable", extra={"error": str(exc)})

        app.state.settings = app_settings
        app.state.embedder = run_embedder
        app.state.vector_store = run_vector_store
        app.state.cache = run_cache
        app.state.llm = run_llm
        app.state.ingestion = IngestionService(app_settings, run_embedder, run_vector_store)
        logger.info(
            "api_started",
            extra={
                "version": app_settings.app_version,
                "environment": app_settings.app_env,
                "collection": run_vector_store.collection_name,
                "embedding_model": run_embedder.model_name,
                "llm_model": run_llm.model_name,
                "hybrid_search": app_settings.hybrid_search_enabled,
                "cache_enabled": app_settings.cache_enabled,
            },
        )
        try:
            yield
        finally:
            if owns_llm:
                await run_llm.close()
            if owns_cache:
                await run_cache.close()
            if owns_vector_store:
                await run_vector_store.close()
            if owns_embedder:
                await run_embedder.close()
            logger.info("api_stopped")

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Production RAG API: hybrid dense + BM25 search, Redis exact and "
            "semantic cache, grounded answers with citations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get("x-request-id")
        request_id = (incoming or uuid.uuid4().hex)[:64]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            logger.exception(
                "request_failed",
                extra={"method": request.method, "path": request.url.path},
            )
            response = JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    detail="Internal server error.", request_id=request_id
                ).model_dump(),
            )
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                },
            )
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = request_id
        return response

    # ------------------------------------------------------------- endpoints
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "name": app_settings.app_name,
            "version": app_settings.app_version,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        state = request.app.state
        settings: Settings = state.settings

        qdrant_ok = await state.vector_store.health()
        qdrant_extra: dict[str, object] = {"collection": state.vector_store.collection_name}
        if qdrant_ok:
            try:
                qdrant_extra["chunks"] = await state.vector_store.count()
            except Exception as exc:
                logger.warning("health_count_failed", extra={"error": str(exc)})
                qdrant_extra["chunks"] = None
                qdrant_ok = False

        cache_ok = await state.cache.ping() if settings.cache_enabled else False

        return HealthResponse(
            status="ok" if qdrant_ok else "degraded",
            app=settings.app_name,
            version=settings.app_version,
            environment=settings.app_env,
            qdrant=ComponentHealth(
                ok=qdrant_ok,
                detail=None if qdrant_ok else "Qdrant is not reachable.",
                extra=qdrant_extra,
            ),
            cache=ComponentHealth(
                ok=cache_ok,
                detail=(
                    None
                    if cache_ok
                    else ("Cache is disabled." if not settings.cache_enabled else "Redis is not reachable.")
                ),
                extra={
                    "enabled": settings.cache_enabled,
                    "semantic_enabled": settings.semantic_cache_enabled,
                },
            ),
            llm=ComponentHealth(
                ok=True,
                detail=None if settings.llm_configured else "No LLM API key: extractive fallback is used.",
                extra={
                    "configured": settings.llm_configured,
                    "model": state.llm.model_name,
                    "base_url": settings.llm_base_url,
                },
            ),
            embedding=ComponentHealth(
                ok=True,
                extra={
                    "provider": settings.embedding_provider,
                    "model": state.embedder.model_name,
                    "dimension": state.embedder.dimension,
                },
            ),
        )

    @app.post(
        "/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
        state = request.app.state
        settings: Settings = state.settings
        filename = file.filename or "untitled"

        try:
            content = await _read_upload(file, settings.max_upload_bytes)
        finally:
            await file.close()

        try:
            result = await state.ingestion.ingest(filename, content)
        except IngestionError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (EmbeddingError, VectorStoreError) as exc:
            logger.error("ingest_dependency_failed", extra={"error": str(exc)})
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="A backend service (embedder or Qdrant) is not available. Try again later.",
            ) from exc

        return IngestResponse(
            document_id=result.document_id,
            filename=result.filename,
            file_type=result.file_type,
            pages=result.pages,
            chunks=result.chunks,
            characters=result.characters,
            embedding_model=result.embedding_model,
            vector_size=result.vector_size,
            processing_ms=result.processing_ms,
            collection=state.vector_store.collection_name,
        )

    @app.post(
        "/query",
        response_model=QueryResponse,
        tags=["documents"],
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        state = request.app.state
        settings: Settings = state.settings
        started = time.perf_counter()

        question = payload.question
        if len(question) > settings.max_query_chars:
            raise HTTPException(
                status_code=422,
                detail=f"question is longer than {settings.max_query_chars} characters.",
            )

        top_k = payload.top_k or settings.retrieval_top_k
        threshold = (
            settings.retrieval_score_threshold
            if payload.score_threshold is None
            else payload.score_threshold
        )
        hybrid = settings.hybrid_search_enabled
        llm_model = state.llm.model_name
        scope = _cache_scope(
            settings,
            state.vector_store.collection_name,
            llm_model,
            top_k,
            threshold,
            hybrid,
        )

        # 1. Exact cache lookup needs no embedding and no Qdrant call.
        cache_result = (
            await state.cache.lookup(question=question, scope=scope)
            if payload.use_cache
            else None
        )

        # 2. Embed the question once. Semantics cache and search reuse it.
        query_embedding: list[float] | None = None
        if cache_result is None or not cache_result.hit:
            try:
                query_embedding = await state.embedder.embed_query(question)
            except EmbeddingError as exc:
                logger.error("query_embedding_failed", extra={"error": str(exc)})
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="The embedding model is not available. Try again later.",
                ) from exc

            if payload.use_cache and settings.semantic_cache_enabled:
                cache_result = await state.cache.lookup(
                    question=question, scope=scope, query_embedding=query_embedding
                )

        if cache_result is not None and cache_result.hit and cache_result.payload is not None:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            cached = cache_result.payload
            response = QueryResponse.model_validate(
                {
                    "question": question,
                    "answer": cached["answer"],
                    "citations": cached["citations"],
                    "model": cached["model"],
                    "usage": cached.get("usage", {}),
                    "latency_ms": latency_ms,
                    "cache_hit": True,
                    "cache_hit_type": cache_result.hit_type,
                    "cache_similarity": cache_result.similarity,
                    "used_fallback": cached.get("used_fallback", False),
                    "retrieved_chunks": cached.get("retrieved_chunks", []),
                    "collection": state.vector_store.collection_name,
                    "hybrid_search": hybrid,
                }
            )
            logger.info(
                "query_completed",
                extra={
                    "question_chars": len(question),
                    "cache_hit": True,
                    "cache_hit_type": cache_result.hit_type,
                    "cache_similarity": cache_result.similarity,
                    "latency_ms": latency_ms,
                    "total_tokens": 0,
                },
            )
            return response

        # 3. Retrieve chunks and generate the answer.
        assert query_embedding is not None
        try:
            chunks: list[RetrievedChunk] = await state.vector_store.search(
                dense_vector=query_embedding,
                query_text=question,
                top_k=top_k,
                score_threshold=threshold,
            )
        except VectorStoreError as exc:
            logger.error("query_search_failed", extra={"error": str(exc)})
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The vector store is not available. Try again later.",
            ) from exc
        except Exception as exc:
            logger.error("query_search_failed", extra={"error": str(exc)})
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The vector store is not available. Try again later.",
            ) from exc

        llm_result = await state.llm.generate_answer(question, chunks)

        citations = [
            CitationModel(
                index=citation.index,
                filename=citation.filename,
                page=citation.page,
                chunk_index=citation.chunk_index,
                score=citation.score,
                snippet=citation.snippet,
                text=citation.text,
            )
            for citation in llm_result.citations
        ]
        retrieved = [RetrievedChunkModel(**_chunk_to_dict(chunk)) for chunk in chunks]  # type: ignore[arg-type]
        usage = UsageModel(
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
        )

        cache_payload: CachePayload = {
            "answer": llm_result.answer,
            "citations": [item.model_dump() for item in citations],
            "model": llm_result.model,
            "usage": usage.model_dump(),
            "used_fallback": llm_result.used_fallback,
            "retrieved_chunks": [item.model_dump() for item in retrieved],
        }
        if payload.use_cache:
            await state.cache.store(
                question=question,
                scope=scope,
                payload=cache_payload,
                query_embedding=query_embedding,
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "query_completed",
            extra={
                "question_chars": len(question),
                "cache_hit": False,
                "cache_hit_type": "miss",
                "chunks": len(chunks),
                "citations": len(citations),
                "model": llm_result.model,
                "prompt_tokens": llm_result.prompt_tokens,
                "completion_tokens": llm_result.completion_tokens,
                "total_tokens": llm_result.total_tokens,
                "llm_latency_ms": llm_result.latency_ms,
                "used_fallback": llm_result.used_fallback,
                "latency_ms": latency_ms,
            },
        )
        return QueryResponse(
            question=question,
            answer=llm_result.answer,
            citations=citations,
            model=llm_result.model,
            usage=usage,
            latency_ms=latency_ms,
            cache_hit=False,
            cache_hit_type="miss",
            cache_similarity=None,
            used_fallback=llm_result.used_fallback,
            retrieved_chunks=retrieved,
            collection=state.vector_store.collection_name,
            hybrid_search=hybrid,
        )

    return app


app = create_app()
