"""Streamlit UI for Enterprise-DocuMind.

Two panels:

* Sidebar  - API address, backend health, and a file uploader (PDF, MD, TXT).
* Chat     - ask questions about the uploaded documents and read answers with
  numbered citations.

Run with the API already running::

    export API_BASE_URL=http://localhost:8000
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=10.0)
ACCEPTED_TYPES = ["pdf", "md", "markdown", "txt"]

st.set_page_config(page_title="Enterprise-DocuMind", page_icon="📚", layout="wide")


# ------------------------------------------------------------------- helpers
def api_url() -> str:
    """Base URL of the API, taken from the sidebar field."""
    return str(st.session_state.get("api_base_url", DEFAULT_API_URL)).rstrip("/")


def api_get(path: str) -> tuple[bool, Any]:
    try:
        response = httpx.get(f"{api_url()}{path}", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return True, response.json()
    except httpx.HTTPStatusError as exc:
        return False, f"HTTP {exc.response.status_code}: {exc.response.text[:300]}"
    except httpx.HTTPError as exc:
        return False, f"Cannot reach the API at {api_url()}: {exc}"


def api_post_json(path: str, payload: dict[str, Any]) -> tuple[bool, Any]:
    try:
        response = httpx.post(f"{api_url()}{path}", json=payload, timeout=REQUEST_TIMEOUT)
    except httpx.HTTPError as exc:
        return False, f"Cannot reach the API at {api_url()}: {exc}"
    if response.status_code >= 400:
        return False, _error_text(response)
    return True, response.json()


def api_post_file(path: str, filename: str, content: bytes, content_type: str) -> tuple[bool, Any]:
    try:
        response = httpx.post(
            f"{api_url()}{path}",
            files={"file": (filename, content, content_type)},
            timeout=REQUEST_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        return False, f"Cannot reach the API at {api_url()}: {exc}"
    if response.status_code >= 400:
        return False, _error_text(response)
    return True, response.json()


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):
        # FastAPI validation errors are a list of dictionaries.
        detail = "; ".join(str(item.get("msg", item)) for item in detail)
    return f"HTTP {response.status_code}: {detail}"


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for citation in citations:
        page = citation.get("page")
        location = f"page {page}" if page is not None else f"chunk {citation.get('chunk_index', 0)}"
        label = (
            f"[{citation.get('index', '?')}] {citation.get('filename', 'unknown')} "
            f"({location}) · score {citation.get('score', 0):.3f}"
        )
        with st.expander(label):
            st.write(citation.get("text") or citation.get("snippet", ""))


def format_meta(result: dict[str, Any]) -> str:
    if result.get("cache_hit"):
        hit_type = result.get("cache_hit_type", "cache")
        similarity = result.get("cache_similarity")
        similarity_text = f" · similarity {similarity:.3f}" if similarity is not None else ""
        return f"cache hit ({hit_type}{similarity_text}) · {result.get('latency_ms', 0):.0f} ms"
    tokens = result.get("usage", {}).get("total_tokens", 0)
    fallback = " · extractive fallback" if result.get("used_fallback") else ""
    return (
        f"model {result.get('model', 'unknown')} · {result.get('latency_ms', 0):.0f} ms "
        f"· {tokens} tokens{fallback}"
    )


# -------------------------------------------------------------------- sidebar
st.sidebar.title("Enterprise-DocuMind")
st.sidebar.caption("Ask questions about your internal documents.")

st.session_state.setdefault("api_base_url", DEFAULT_API_URL)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_key", 0)

st.session_state["api_base_url"] = st.sidebar.text_input(
    "API base URL", value=st.session_state["api_base_url"]
)

if st.sidebar.button("Check health", use_container_width=True):
    ok, data = api_get("/health")
    if ok:
        status_text = data.get("status", "unknown")
        (st.sidebar.success if status_text == "ok" else st.sidebar.warning)(
            f"API status: {status_text}"
        )
        components = {
            "Qdrant": data.get("qdrant", {}),
            "Cache": data.get("cache", {}),
            "LLM": data.get("llm", {}),
            "Embedding": data.get("embedding", {}),
        }
        for name, component in components.items():
            icon = "✅" if component.get("ok") else "⚠️"
            detail = component.get("detail") or ""
            st.sidebar.write(f"{icon} **{name}**: {detail}")
        chunks = data.get("qdrant", {}).get("extra", {}).get("chunks")
        if chunks is not None:
            st.sidebar.caption(f"Stored chunks: {chunks}")
    else:
        st.sidebar.error(data)

st.sidebar.divider()
st.sidebar.subheader("Upload documents")
uploaded = st.sidebar.file_uploader(
    "Choose a PDF, Markdown or text file",
    type=ACCEPTED_TYPES,
    key=f"uploader_{st.session_state['upload_key']}",
)

if uploaded is not None and st.sidebar.button("Ingest file", use_container_width=True):
    with st.sidebar.spinner("Ingesting..."):
        ok, result = api_post_file(
            "/ingest",
            uploaded.name,
            uploaded.getvalue(),
            uploaded.type or "application/octet-stream",
        )
    if ok:
        st.sidebar.success(
            f"Stored {result['chunks']} chunks from {result['filename']} "
            f"({result['pages']} pages, {result['processing_ms']:.0f} ms)."
        )
        st.session_state["upload_key"] += 1
    else:
        st.sidebar.error(result)

st.sidebar.divider()
if st.sidebar.button("Clear chat", use_container_width=True):
    st.session_state["messages"] = []


# ----------------------------------------------------------------------- chat
st.title("Document Q&A")
st.caption("Answers come only from the documents you upload. Numbers like [1] point to sources.")

if not st.session_state["messages"]:
    st.info("Upload a document in the sidebar, then ask a question below.")

with st.form("ask_form", clear_on_submit=True):
    col_question, col_button = st.columns([5, 1])
    question = col_question.text_input(
        "Question",
        placeholder="What is the refund policy?",
        label_visibility="collapsed",
    )
    submitted = col_button.form_submit_button("Ask", use_container_width=True)

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            citations = message.get("citations") or []
            render_citations(citations)
            if message.get("meta"):
                st.caption(message["meta"])

if submitted and question.strip():
    st.session_state["messages"].append({"role": "user", "content": question.strip()})
    with st.chat_message("user"):
        st.markdown(question.strip())

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and writing the answer..."):
            ok, result = api_post_json("/query", {"question": question.strip()})
        if ok:
            st.markdown(result["answer"])
            render_citations(result.get("citations", []))
            meta = format_meta(result)
            st.caption(meta)
            with st.expander("Diagnostics"):
                st.json(
                    {
                        "collection": result.get("collection"),
                        "hybrid_search": result.get("hybrid_search"),
                        "cache_hit": result.get("cache_hit"),
                        "cache_hit_type": result.get("cache_hit_type"),
                        "cache_similarity": result.get("cache_similarity"),
                        "model": result.get("model"),
                        "usage": result.get("usage"),
                        "latency_ms": result.get("latency_ms"),
                        "used_fallback": result.get("used_fallback"),
                    }
                )
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result.get("citations", []),
                    "meta": meta,
                }
            )
        else:
            st.error(result)
            st.session_state["messages"].append(
                {"role": "assistant", "content": f"Request failed. {result}", "citations": []}
            )
