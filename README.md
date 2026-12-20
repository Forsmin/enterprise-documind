# Enterprise-DocuMind

## 🎥 Architecture Walkthrough & Design Decisions (2-Min Video)

<video src="https://github.com/Forsmin/enterprise-documind/raw/main/docs/enterprise_documind_demo.mp4" controls="controls" style="max-width: 100%;">
</video>

## 📸 Live Demo & API Preview

### Chat Interface & Citations (Streamlit UI)

![Chat Interface](docs/ui-demo.png)

### Interactive API Documentation (FastAPI Swagger)

![API Docs](docs/api-docs.png)

A production RAG pipeline with hybrid search and two-level caching.

Upload PDF, Markdown or text files. Ask questions in natural language. The API
returns an answer with citations (file name, page number and chunk text), token
usage, latency and cache information.

!\[Python](https://img.shields.io/badge/Python-3.11%2B-blue)
!\[FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688)
!\[Qdrant](https://img.shields.io/badge/Qdrant-1.20-red)
!\[Redis](https://img.shields.io/badge/Redis-8.2-dc382d)

## Features

* **Grounded answers with citations.** The LLM sees only the retrieved chunks.
Every answer points to the file and page it came from.
* **Hybrid search.** Qdrant runs a dense (embedding) search and a sparse BM25
search. Reciprocal Rank Fusion (RRF) merges both ranked lists.
* **Two-level cache in Redis.** An exact cache (question hash) and a semantic
cache (question embedding, cosine similarity >= 0.95). Cache hits skip the
embedder, Qdrant and the LLM.
* **Graceful degradation.** If Redis is down, every lookup is a miss and the API
still answers. If no LLM key is set, or the LLM call fails, the API returns an
extractive answer from the best passages and sets `used\_fallback=true`.
* **Local embeddings.** `sentence-transformers` (`all-MiniLM-L6-v2`) runs on
CPU. No API key is needed. Any OpenAI-compatible embedding endpoint is also
supported.
* **Any OpenAI-compatible LLM.** OpenAI, Groq, OpenRouter, vLLM and others work
by changing `LLM\_BASE\_URL` and `LLM\_MODEL`.
* **Safe re-upload.** The same file (same name and same content) maps to the
same document ID. Re-uploading it replaces its chunks, so it creates no
duplicates. A changed file gets a new document ID and is stored as a new
version.
* **Structured JSON logs.** Every request logs latency, token usage and cache
hit or miss. Each response carries an `X-Request-ID` header.
* **Health endpoint.** `/health` reports Qdrant, Redis, LLM and embedder status.
* **Streamlit UI.** Upload documents, ask questions and read citations.

## Architecture

```mermaid
flowchart LR
    subgraph Client\["Clients"]
        UI\["Streamlit UI<br/>ui/streamlit\_app.py"]
        CURL\["curl / any HTTP client"]
    end

    subgraph API\["FastAPI app - app/main.py"]
        ING\["POST /ingest<br/>validate + parse + chunk"]
        QRY\["POST /query<br/>cache -> retrieve -> answer"]
        HLT\["GET /health"]
    end

    subgraph Services\["Services - app/services"]
        EMB\["Embedder<br/>local MiniLM or OpenAI-compatible"]
        VEC\["VectorStore<br/>Qdrant dense + sparse BM25, RRF fusion"]
        CAC\["CacheService<br/>exact + semantic cache"]
        LLM\["LLMService<br/>prompt, citations, fallback"]
    end

    QD\[("Qdrant<br/>collection: documind\_chunks\_provider\_dim")]
    RD\[("Redis<br/>exact keys + semantic index")]
    OAI\["OpenAI-compatible LLM API"]

    UI -->|HTTP JSON, multipart upload| ING
    UI -->|HTTP JSON| QRY
    UI -->|HTTP JSON| HLT
    CURL --> ING
    CURL --> QRY

    ING -->|"parse PDF/MD/TXT, split with<br/>RecursiveCharacterTextSplitter"| EMB
    EMB -->|"dense vectors"| VEC
    VEC -->|"chunks + metadata<br/>filename, page, chunk\_index"| QD

    QRY -->|"1. exact lookup by question hash"| CAC
    CAC -->|"read / write"| RD
    QRY -->|"2. embed question"| EMB
    EMB -->|"question vector"| QRY
    QRY -->|"3. semantic lookup by cosine similarity"| CAC
    QRY -->|"4. hybrid search: dense + sparse, RRF"| VEC
    VEC -->|"top-k chunks"| QRY
    QD -->|"ranked chunks"| VEC
    QRY -->|"5. question + numbered sources"| LLM
    LLM -->|"chat completions"| OAI
    OAI -->|"answer with \[n] citations"| LLM
    LLM -->|"answer, citations, token usage"| QRY
    QRY -->|"6. store answer in cache"| CAC
    QRY -->|"answer + citations + diagnostics"| Client
```

Request flow for `POST /query`:

1. Exact cache lookup in Redis. A hit returns at once.
2. Embed the question with the same embedder used for the documents.
3. Semantic cache lookup. A hit returns at once.
4. Hybrid search in Qdrant (dense + BM25, fused with RRF). If
`HYBRID\_SEARCH\_ENABLED=false`, only the dense search runs.
5. Build a prompt with numbered sources and call the LLM. On failure, use the
extractive fallback.
6. Store the answer in the exact and semantic cache, then return it.

## Project structure

```text
enterprise-documind/
├── app/
│   ├── \_\_init\_\_.py
│   ├── main.py                  # FastAPI app, routes, middleware, DI
│   ├── config.py                # Pydantic settings from environment / .env
│   ├── logging\_config.py        # JSON logger with request id
│   ├── models.py                # Request and response models
│   └── services/
│       ├── \_\_init\_\_.py
│       ├── ingestion.py         # PDF/MD/TXT parsing, chunking, upsert
│       ├── embeddings.py        # local / OpenAI-compatible embedders
│       ├── vector\_store.py      # Qdrant collection, hybrid search
│       ├── cache.py             # Redis exact + semantic cache
│       └── llm\_service.py       # prompts, LLM call, citations, fallback
├── ui/
│   └── streamlit\_app.py         # Streamlit chat and upload UI
├── tests/
│   └── test\_api.py              # Offline API tests with fakes
├── Dockerfile
├── docker-compose.yml
├── pytest.ini                   # Adds the project root to PYTHONPATH for pytest
├── requirements.txt
├── .env.example
└── README.md
```

## Quick start (Docker Compose)

You need Docker with the Compose plugin.

```bash
cp .env.example .env
# Optional: set LLM\_API\_KEY in .env for LLM answers.
docker compose up --build
```

|Service|URL|Purpose|
|-|-|-|
|API|http://localhost:8000|FastAPI, docs at `/docs`|
|API health|http://localhost:8000/health|Status of each dependency|
|UI|http://localhost:8501|Streamlit interface|
|Qdrant|http://localhost:6333/dashboard|Vector database dashboard|
|Redis|localhost:6379|Query cache|

The first request that needs embeddings downloads `all-MiniLM-L6-v2` into the
`model\_cache` volume. This needs internet access once.

Without `LLM\_API\_KEY`, the API still works. Answers come from the extractive
fallback and are marked with `used\_fallback=true`.

## Quick start (without Docker)

You need Python 3.11 or newer, plus a running Qdrant and Redis. You can start
only those two with Compose:

```bash
docker compose up -d qdrant redis
```

Then install and run the API and the UI:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the UI:

```bash
streamlit run ui/streamlit\_app.py
```

## Configuration

Copy `.env.example` to `.env`. Every variable is optional and has a safe
default.

|Variable|Default|Purpose|
|-|-|-|
|`APP\_ENV`|`development`|`development`, `staging`, `production` or `test`|
|`LOG\_LEVEL`|`INFO`|Log level|
|`LOG\_JSON`|`true`|Write one JSON object per log line|
|`CORS\_ORIGINS`|`\*`|Allowed origins, comma-separated|
|`MAX\_QUERY\_CHARS`|`2000`|Max question length accepted by `/query`|
|`LLM\_API\_KEY`|empty|Key for the LLM and OpenAI embeddings. Empty = fallback mode|
|`LLM\_BASE\_URL`|`https://api.openai.com/v1`|OpenAI-compatible base URL|
|`LLM\_MODEL`|`gpt-4o-mini`|Chat model name|
|`LLM\_TEMPERATURE`|`0.1`|Sampling temperature|
|`LLM\_MAX\_TOKENS`|`700`|Max tokens in the answer|
|`LLM\_TIMEOUT\_SECONDS`|`60`|LLM request timeout|
|`LLM\_MAX\_RETRIES`|`2`|LLM client retries on network errors|
|`LLM\_MAX\_CONTEXT\_CHARS`|`8000`|Max characters of sources sent to the LLM|
|`EMBEDDING\_PROVIDER`|`local`|`local` (sentence-transformers) or `openai`|
|`LOCAL\_EMBEDDING\_MODEL`|`all-MiniLM-L6-v2`|Local model name (384 dims)|
|`OPENAI\_EMBEDDING\_MODEL`|`text-embedding-3-small`|Embedding model for `openai` provider|
|`EMBEDDING\_DIMENSION`|empty|Override the vector size derived from the model name|
|`EMBEDDING\_BATCH\_SIZE`|`32`|Chunks embedded per batch|
|`QDRANT\_URL`|`http://localhost:6333`|Qdrant HTTP URL|
|`QDRANT\_API\_KEY`|empty|Qdrant API key, if any|
|`QDRANT\_COLLECTION`|`documind\_chunks`|Collection prefix|
|`QDRANT\_TIMEOUT\_SECONDS`|`30`|Qdrant client timeout|
|`UPSERT\_BATCH\_SIZE`|`64`|Points per upsert call|
|`REDIS\_URL`|`redis://localhost:6379/0`|Redis URL|
|`REDIS\_SOCKET\_TIMEOUT\_SECONDS`|`2`|Redis connect and read timeout|
|`HYBRID\_SEARCH\_ENABLED`|`true`|Dense + BM25 fusion; `false` = dense only|
|`RETRIEVAL\_TOP\_K`|`5`|Default number of chunks returned to the LLM|
|`RETRIEVAL\_SCORE\_THRESHOLD`|`0.25`|Minimum dense cosine similarity|
|`HYBRID\_CANDIDATE\_LIMIT`|`20`|Candidates per retriever before fusion|
|`CACHE\_ENABLED`|`true`|Enable the Redis cache|
|`CACHE\_TTL\_SECONDS`|`3600`|Cache entry lifetime|
|`SEMANTIC\_CACHE\_ENABLED`|`true`|Cache paraphrased questions|
|`SEMANTIC\_CACHE\_THRESHOLD`|`0.95`|Cosine similarity needed for a semantic hit|
|`SEMANTIC\_CACHE\_MAX\_ENTRIES`|`200`|Max semantic entries per scope|
|`SEMANTIC\_CACHE\_MIN\_QUERY\_CHARS`|`12`|Shorter questions use exact cache only|
|`CHUNK\_SIZE`|`1000`|Characters per chunk|
|`CHUNK\_OVERLAP`|`150`|Overlap between chunks|
|`MAX\_UPLOAD\_MB`|`20`|Upload size limit|
|`ALLOWED\_EXTENSIONS`|`.pdf,.md,.markdown,.txt`|Allowed file types|
|`API\_BASE\_URL`|`http://localhost:8000`|API URL used by the Streamlit UI|

The Qdrant collection name is `<QDRANT\_COLLECTION>\_<EMBEDDING\_PROVIDER>\_<DIMENSION>`,
for example `documind\_chunks\_local\_384`. Vectors from different embedding
models never mix.

## API

Full interactive documentation: http://localhost:8000/docs

### Upload a document

```bash
curl -X POST http://localhost:8000/ingest \\
  -F "file=@handbook.pdf"
```

Response (`201 Created`):

```json
{
  "document\_id": "5b2f0c1e-6a4a-52d3-9d2e-2f0d6f7a1c11",
  "filename": "handbook.pdf",
  "file\_type": "pdf",
  "pages": 12,
  "chunks": 48,
  "characters": 41230,
  "embedding\_model": "local:all-MiniLM-L6-v2",
  "vector\_size": 384,
  "processing\_ms": 1520.4,
  "collection": "documind\_chunks\_local\_384"
}
```

Errors: `400` for bad file type, empty file or unreadable PDF; `413` when the
file is larger than `MAX\_UPLOAD\_MB`; `503` when the embedder or Qdrant is down.

### Ask a question

```bash
curl -X POST http://localhost:8000/query \\
  -H "Content-Type: application/json" \\
  -d '{"question": "What is the refund policy?", "top\_k": 5}'
```

Response (`200 OK`):

```json
{
  "question": "What is the refund policy?",
  "answer": "Customers may request a refund within 30 days of purchase \[1].",
  "citations": \[
    {
      "index": 1,
      "filename": "handbook.pdf",
      "page": 7,
      "chunk\_index": 2,
      "score": 0.82,
      "snippet": "Refund policy: customers may request a refund within 30 days...",
      "text": "Refund policy: customers may request a refund within 30 days of purchase. ..."
    }
  ],
  "model": "gpt-4o-mini",
  "usage": {"prompt\_tokens": 910, "completion\_tokens": 42, "total\_tokens": 952},
  "latency\_ms": 1340.2,
  "cache\_hit": false,
  "cache\_hit\_type": "miss",
  "cache\_similarity": null,
  "used\_fallback": false,
  "retrieved\_chunks": \[
    {
      "chunk\_id": "9f1c2d3e-0a4b-5c6d-8e7f-1a2b3c4d5e6f",
      "filename": "handbook.pdf",
      "page": 7,
      "chunk\_index": 2,
      "score": 0.82,
      "source\_id": "3a4b5c6d-...",
      "file\_type": "pdf",
      "text": "Refund policy: customers may request a refund within 30 days of purchase. ..."
    }
  ],
  "collection": "documind\_chunks\_local\_384",
  "hybrid\_search": true
}
```

Request fields:

|Field|Type|Default|Notes|
|-|-|-|-|
|`question`|string|required|1 to 20000 characters after trim; max `MAX\_QUERY\_CHARS` used|
|`top\_k`|int|`RETRIEVAL\_TOP\_K`|1 to 50|
|`score\_threshold`|float|`RETRIEVAL\_SCORE\_THRESHOLD`|-1.0 to 1.0, dense similarity|
|`use\_cache`|bool|`true`|`false` skips cache lookup and store|

Response fields of note: `cache\_hit` and `cache\_hit\_type` (`exact`, `semantic`
or `miss`), `cache\_similarity`, `used\_fallback`, `usage` (token counts; zeros
for cache hits) and `latency\_ms`.

When no chunk is relevant, the answer is
`"I could not find this information in the uploaded documents."` and
`citations` is empty.

### Health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "app": "Enterprise-DocuMind",
  "version": "1.0.0",
  "environment": "production",
  "qdrant": {"ok": true, "detail": null, "extra": {"collection": "documind\_chunks\_local\_384", "chunks": 48}},
  "cache": {"ok": true, "detail": null, "extra": {"enabled": true, "semantic\_enabled": true}},
  "llm": {"ok": true, "detail": null, "extra": {"configured": true, "model": "gpt-4o-mini", "base\_url": "https://api.openai.com/v1"}},
  "embedding": {"ok": true, "detail": null, "extra": {"provider": "local", "model": "local:all-MiniLM-L6-v2", "dimension": 384}}
}
```

`status` is `degraded` when Qdrant is not reachable. The API still starts in
that case, so `/health` can report the problem.

## Design decisions

* **Hybrid search instead of dense-only.** Embeddings miss exact terms such as
product codes, names and acronyms. The BM25 sparse retriever finds them.
RRF merges both lists by rank, so no score normalisation is needed. The dense
side keeps `score\_threshold`; the sparse side uses Qdrant's built-in IDF.
* **Two-level cache with a scope.** Exact cache keys are `sha256` of the
normalised question plus a scope string (collection, model, `top\_k`,
threshold, hybrid flag). Answers are never shared when a setting differs.
Semantic entries store the question vector as base64 float32. Each scope has
a sorted-set index capped by `SEMANTIC\_CACHE\_MAX\_ENTRIES`; the oldest entries
are evicted.
* **Cache fails open.** Redis errors set a 15-second backoff, so a down Redis
does not add a timeout to every request.
* **Chunk first, then embed in batches.** Each chunk keeps its page number for
PDFs. Chunk IDs come from document ID and index, so re-ingest is idempotent.
* **New chunks before old chunks are deleted.** The document ID is a UUIDv5 of
the file name and the content hash. Re-uploading identical content replaces
the same points in place. Old chunks of that document that no longer exist
are removed. An upload that fails leaves the stored document unchanged.
* **Fallback answer instead of an error.** No key or an LLM outage gives a
useful extractive answer with citations and `used\_fallback=true`.
* **Prompt injection guard.** The system prompt tells the LLM to treat sources
as data and to cite every fact with `\[n]`. If the sources do not contain the
answer, the LLM must return the fixed "could not find" sentence.
* **Testable by injection.** `create\_app(settings, embedder=, vector\_store=, cache=, llm=)` accepts fake services. The API tests need no servers.

## Tests

The tests use fakes: an 8-dimension hashed embedder, in-memory Qdrant
(`AsyncQdrantClient(":memory:")`), `fakeredis` and an LLM service without a
key. They need no network and no Docker.

```bash
pip install -r requirements.txt
pytest -q
```

The suite covers: health and its details, request id handling, text and
Markdown upload, chunk counts, idempotent re-upload, changed-file re-upload,
bad extension, empty file, path traversal in the file name, answers with
citations, exact cache hit, semantic cache hit, `use\_cache=false`,
no-document answer and `422` validation errors.

## Limitations

* The semantic cache compares the question against every stored entry of the
scope in Python. The entry cap (200) keeps this fast. A vector index in Redis
would scale better.
* The sparse BM25 vector uses a small English stopword list.
* A changed file uploaded under the same name is stored as a new document.
The API has no delete endpoint yet, so old versions stay in the collection.
* The tests do not use a real LLM, a real embedding model or real servers.
Those paths need a full Docker Compose run on your machine.

