"""Document ingestion: parse uploads, split into chunks, embed and store.

Supported formats: PDF (one section per page, with page numbers), Markdown
and plain text. Chunks are created with LangChain's
``RecursiveCharacterTextSplitter`` inside each page, so every chunk keeps the
exact page number it came from.

The same file uploaded twice maps to the same ``source_id`` (UUIDv5 of the
file name and content hash). Old chunks of that document are replaced, so
re-uploading never creates duplicates.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import Settings
from app.logging_config import get_logger
from app.services.embeddings import Embedder
from app.services.vector_store import ChunkRecord, VectorStore

logger = get_logger(__name__)

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class IngestionError(ValueError):
    """The uploaded document is invalid or has no readable text."""


@dataclass(slots=True)
class ExtractedPage:
    """Text extracted from one page (``page`` is None for non-paged files)."""

    page: int | None
    text: str


@dataclass(slots=True)
class IngestionResult:
    """Summary of one successful ingestion."""

    document_id: str
    filename: str
    file_type: str
    pages: int
    chunks: int
    characters: int
    embedding_model: str
    vector_size: int
    processing_ms: float


def detect_file_type(extension: str) -> str:
    """Map a lowercase file extension to ``pdf``, ``markdown`` or ``text``."""
    if extension == ".pdf":
        return "pdf"
    if extension in {".md", ".markdown"}:
        return "markdown"
    return "text"


def _extract_pdf_pages(content: bytes) -> list[ExtractedPage]:
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                password_type = reader.decrypt("")
            except Exception as exc:
                raise IngestionError("The PDF is password protected.") from exc
            if password_type == 0:
                raise IngestionError("The PDF is password protected.")

        pages: list[ExtractedPage] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                # One unreadable page must not fail the whole document.
                text = ""
            pages.append(ExtractedPage(page=number, text=text))
        return pages
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("The PDF could not be read. The file may be damaged.") from exc


def extract_pages(content: bytes, file_type: str) -> list[ExtractedPage]:
    """Extract text sections from raw file bytes."""
    if file_type == "pdf":
        return _extract_pdf_pages(content)
    text = content.decode("utf-8-sig", errors="replace")
    return [ExtractedPage(page=None, text=text)]


def chunk_pages(
    pages: list[ExtractedPage], chunk_size: int, chunk_overlap: int
) -> list[tuple[int | None, str]]:
    """Split pages into clean chunks. Returns ``(page_number, text)`` pairs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[tuple[int | None, str]] = []
    for page in pages:
        text = _MULTI_NEWLINE_RE.sub("\n\n", page.text).strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            cleaned = piece.strip()
            if cleaned and any(character.isalnum() for character in cleaned):
                chunks.append((page.page, cleaned))
    return chunks


class IngestionService:
    """Turns an uploaded file into embedded, searchable chunks."""

    def __init__(self, settings: Settings, embedder: Embedder, vector_store: VectorStore) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vector_store = vector_store

    async def ingest(self, filename: str, content: bytes) -> IngestionResult:
        """Validate, parse, chunk, embed and store one uploaded document."""
        started = time.perf_counter()

        # Keep only the base name: never trust a client-supplied path.
        safe_name = Path(filename.replace("\\", "/")).name.strip() or "untitled"
        extension = Path(safe_name).suffix.lower()
        allowed = self._settings.allowed_extension_set
        if extension not in allowed:
            raise IngestionError(
                f"Unsupported file type '{extension or 'none'}'. "
                f"Allowed types: {', '.join(sorted(allowed))}."
            )
        if not content:
            raise IngestionError("The uploaded file is empty.")
        if len(content) > self._settings.max_upload_bytes:
            raise IngestionError(
                f"The file is larger than the {self._settings.max_upload_mb:g} MB limit."
            )

        file_type = detect_file_type(extension)
        pages = await asyncio.to_thread(extract_pages, content, file_type)
        raw_chunks = chunk_pages(
            pages, self._settings.chunk_size, self._settings.chunk_overlap
        )
        if not raw_chunks:
            raise IngestionError(
                "No readable text was found in the document. "
                "Scanned PDFs need OCR before upload."
            )

        texts = [text for _page, text in raw_chunks]
        vectors = await self._embedder.embed_documents(texts)

        digest = hashlib.sha256(content).hexdigest()
        document_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"documind:{safe_name}:{digest}")
        )
        ingested_at = datetime.now(timezone.utc).isoformat()

        records: list[ChunkRecord] = []
        for index, ((page_number, text), vector) in enumerate(zip(raw_chunks, vectors)):
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}"))
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=text,
                    dense_vector=vector,
                    payload={
                        "text": text,
                        "filename": safe_name,
                        "file_type": file_type,
                        "page": page_number,
                        "chunk_index": index,
                        "source_id": document_id,
                        "char_count": len(text),
                        "ingested_at": ingested_at,
                        "embedding_model": self._embedder.model_name,
                    },
                )
            )

        stored = await self._vector_store.replace_document(document_id, records)
        processing_ms = round((time.perf_counter() - started) * 1000, 2)

        result = IngestionResult(
            document_id=document_id,
            filename=safe_name,
            file_type=file_type,
            pages=len(pages),
            chunks=stored,
            characters=sum(len(text) for text in texts),
            embedding_model=self._embedder.model_name,
            vector_size=self._embedder.dimension,
            processing_ms=processing_ms,
        )
        logger.info(
            "document_ingested",
            extra={
                "document_id": document_id,
                "file_name": safe_name,
                "file_type": file_type,
                "pages": result.pages,
                "chunks": result.chunks,
                "characters": result.characters,
                "embedding_model": result.embedding_model,
                "processing_ms": processing_ms,
            },
        )
        return result
