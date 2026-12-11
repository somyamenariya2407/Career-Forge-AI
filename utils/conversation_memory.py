"""Token-efficient conversational memory for CareerForge AI Resume Q&A.

The module keeps the latest exchanges verbatim, creates a compact extractive
summary of older exchanges, and indexes archived exchanges locally with the
same SentenceTransformer + FAISS stack used by resume RAG. No extra LLM call is
needed to maintain memory.
"""

from __future__ import annotations

import re
from typing import Any

RECENT_EXCHANGES = 3
MEMORY_TOP_K = 2
MEMORY_MIN_SIMILARITY = 0.20
MAX_SUMMARY_CHARS = 1400
MAX_RECENT_CHARS = 2400
MAX_RETRIEVED_MEMORY_CHARS = 2200
MAX_PROMPT_CHARS = 24000  # Roughly 6K tokens using a 4-char/token estimate.


def empty_memory_state() -> dict:
    """Return a fresh, Streamlit-session-safe memory state."""
    return {
        "summary": "",
        "summarized_exchange_count": 0,
        "indexed_exchange_count": 0,
        "index": None,
        "chunks": [],
        "last_retrieved_count": 0,
        "last_memory_status": "Not initialized",
    }


def _valid_messages(chat_history: list) -> list:
    if not isinstance(chat_history, list):
        raise ValueError("chat_history must be a list.")
    return [
        message for message in chat_history
        if isinstance(message, dict)
        and message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
        and message["content"].strip()
    ]


def build_exchange_documents(chat_history: list) -> list:
    """Pair user/assistant messages into searchable conversation documents."""
    messages = _valid_messages(chat_history)
    exchanges = []
    pending_user = None

    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        if role == "user":
            if pending_user is not None:
                exchanges.append({
                    "text": f"User: {pending_user}",
                    "exchange_id": len(exchanges),
                })
            pending_user = content
        elif role == "assistant":
            if pending_user is None:
                exchanges.append({
                    "text": f"Assistant: {content}",
                    "exchange_id": len(exchanges),
                })
            else:
                exchanges.append({
                    "text": f"User: {pending_user}\nAssistant: {content}",
                    "exchange_id": len(exchanges),
                })
                pending_user = None

    if pending_user is not None:
        exchanges.append({
            "text": f"User: {pending_user}",
            "exchange_id": len(exchanges),
        })
    return exchanges


def _first_sentences(text: str, limit: int = 2) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:limit])[:360]


def update_extract_summary(existing_summary: str, new_exchanges: list) -> str:
    """Update a small extractive summary without spending LLM tokens."""
    lines = [existing_summary.strip()] if existing_summary and existing_summary.strip() else []
    for exchange in new_exchanges:
        text = exchange.get("text", "")
        user_match = re.search(r"User:\s*(.*?)(?=\nAssistant:|$)", text, re.S)
        assistant_match = re.search(r"Assistant:\s*(.*)$", text, re.S)
        user_part = _first_sentences(user_match.group(1), 1) if user_match else ""
        assistant_part = _first_sentences(assistant_match.group(1), 1) if assistant_match else ""
        if user_part:
            lines.append(f"User discussed: {user_part}")
        if assistant_part:
            lines.append(f"Key response: {assistant_part}")

    # Keep the newest summary facts. Full archived exchanges remain searchable
    # in FAISS, so trimming this overview does not delete the underlying memory.
    summary = "\n".join(lines)
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[-MAX_SUMMARY_CHARS:]
    return summary


def estimate_tokens(text: str) -> int:
    """Conservative, model-independent token estimate (not an exact tokenizer)."""
    return max(1, (len(text or "") + 3) // 4)


def _recent_history_text(exchanges: list, count: int = RECENT_EXCHANGES) -> str:
    recent = exchanges[-count:] if count else []
    return "\n\n".join(item["text"] for item in recent)[-MAX_RECENT_CHARS:]


def _ensure_faiss_index(memory_state: dict, new_documents: list) -> None:
    """Incrementally add newly archived exchanges to a local FAISS index."""
    if not new_documents:
        return

    # Lazy imports keep pure memory helpers testable and allow graceful fallback
    # if optional ML dependencies are unavailable in a deployment.
    import faiss
    import numpy as np
    from utils.embeddings import create_embeddings

    texts = [item["text"] for item in new_documents]
    vectors = np.asarray(create_embeddings(texts), dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(new_documents):
        raise ValueError("Conversation embeddings have an invalid shape.")
    faiss.normalize_L2(vectors)

    index = memory_state.get("index")
    if index is None:
        index = faiss.IndexFlatIP(vectors.shape[1])
        memory_state["index"] = index
    elif index.d != vectors.shape[1]:
        raise ValueError("Conversation memory embedding dimension changed.")

    index.add(vectors)
    memory_state.setdefault("chunks", []).extend(new_documents)


def _retrieve_memories(memory_state: dict, query: str, top_k: int = MEMORY_TOP_K) -> list:
    index = memory_state.get("index")
    chunks = memory_state.get("chunks", [])
    if index is None or not chunks or index.ntotal == 0 or not query.strip():
        return []

    import faiss
    import numpy as np
    from utils.embeddings import create_embeddings

    vector = np.asarray(create_embeddings([query]), dtype="float32")
    faiss.normalize_L2(vector)
    scores, indices = index.search(vector, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks) or float(score) < MEMORY_MIN_SIMILARITY:
            continue
        results.append({"similarity": float(score), "text": chunks[idx]["text"]})
    return results


def build_conversation_context(
    chat_history: list,
    memory_state: dict | None,
    current_question: str,
) -> dict:
    """Prepare summary, recent window and relevant archived conversation memory."""
    if memory_state is None:
        memory_state = empty_memory_state()

    exchanges = build_exchange_documents(chat_history)
    archived_count = max(0, len(exchanges) - RECENT_EXCHANGES)
    new_summary_items = exchanges[memory_state.get("summarized_exchange_count", 0):archived_count]
    if new_summary_items:
        memory_state["summary"] = update_extract_summary(
            memory_state.get("summary", ""), new_summary_items
        )
        memory_state["summarized_exchange_count"] = archived_count

    indexed_count = memory_state.get("indexed_exchange_count", 0)
    new_index_items = exchanges[indexed_count:archived_count]
    status = (
        "Semantic conversation retrieval active"
        if memory_state.get("index") is not None
        else "Recent conversation window active"
    )
    if new_index_items:
        try:
            _ensure_faiss_index(memory_state, new_index_items)
            memory_state["indexed_exchange_count"] = archived_count
        except Exception as error:
            # Do not block the main Resume Q&A if the local memory index fails.
            memory_state["last_memory_error"] = type(error).__name__
            status = "Recent + summary memory (semantic index unavailable)"
    elif memory_state.get("index") is None and archived_count:
        status = "Recent + summary memory (semantic index not built)"

    recent_text = _recent_history_text(exchanges)
    retrieval_query = f"{current_question}\n\nRecent conversation:\n{recent_text}".strip()
    try:
        retrieved = _retrieve_memories(memory_state, retrieval_query)
    except Exception as error:
        memory_state["last_memory_error"] = type(error).__name__
        retrieved = []
        status = "Recent + summary memory (semantic retrieval unavailable)"

    retrieved_text = "\n\n".join(
        f"Relevant earlier exchange (similarity {item['similarity']:.2f}):\n{item['text']}"
        for item in retrieved
    )[:MAX_RETRIEVED_MEMORY_CHARS]

    memory_state["last_retrieved_count"] = len(retrieved)
    memory_state["last_memory_status"] = status

    return {
        "summary": memory_state.get("summary", "")[:MAX_SUMMARY_CHARS],
        "recent": recent_text,
        "retrieved": retrieved_text,
        "retrieved_count": len(retrieved),
        "archived_exchange_count": archived_count,
        "recent_exchange_count": min(len(exchanges), RECENT_EXCHANGES),
        "status": status,
    }


def enforce_prompt_char_budget(
    resume_context: str,
    summary: str,
    recent: str,
    retrieved: str,
    question: str,
    max_chars: int = MAX_PROMPT_CHARS,
) -> dict:
    """Trim low-priority memory first while retaining resume evidence and question."""
    sections = {
        "resume": (resume_context or "")[:10000],
        "summary": (summary or "")[:MAX_SUMMARY_CHARS],
        "recent": (recent or "")[:MAX_RECENT_CHARS],
        "retrieved": (retrieved or "")[:MAX_RETRIEVED_MEMORY_CHARS],
        "question": question or "",
    }
    # The overall prompt also includes fixed instructions, so reserve 3,000 chars.
    budget = max(2000, max_chars - 3000)
    total = sum(len(value) for value in sections.values())
    for key in ("retrieved", "recent", "summary", "resume"):
        if total <= budget:
            break
        excess = total - budget
        value = sections[key]
        new_length = max(0, len(value) - excess)
        sections[key] = value[-new_length:] if key in {"summary", "recent"} and new_length else value[:new_length]
        total = sum(len(value) for value in sections.values())
    return sections
