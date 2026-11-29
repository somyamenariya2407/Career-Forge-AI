"""
Resume Vector Store.

Builds and searches a FAISS index using centralized embeddings.
"""

import numpy as np
import faiss

from utils.embeddings import create_embeddings


def build_vector_store(chunks):
    """Build a FAISS vector store from structured resume chunks."""
    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list.")
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunks.")

    valid_chunks = [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk.get("text").strip()
    ]

    if not valid_chunks:
        raise ValueError("No valid text chunks were found.")

    texts = [chunk["text"] for chunk in valid_chunks]
    embeddings = create_embeddings(texts)

    if embeddings is None:
        raise ValueError("Embedding generation failed.")

    embeddings = np.asarray(embeddings, dtype="float32")
    if len(embeddings.shape) != 2 or embeddings.shape[0] != len(valid_chunks):
        raise ValueError("Invalid embedding dimensions generated.")

    vector_dimension = embeddings.shape[1]
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(vector_dimension)
    index.add(embeddings)

    return {
        "index": index,
        "chunks": valid_chunks,
    }


def search_vector_store(vector_store, query, top_k=3):
    """Search the FAISS vector store and return ranked results."""
    if not isinstance(vector_store, dict):
        raise ValueError("vector_store must be a dictionary.")
    if "index" not in vector_store or "chunks" not in vector_store:
        raise ValueError("Vector store is missing index or chunks.")
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    index = vector_store["index"]
    chunks = vector_store["chunks"]

    if index.ntotal == 0:
        return []

    top_k = max(1, min(int(top_k), index.ntotal))
    query_embedding = np.asarray(create_embeddings([query]), dtype="float32")

    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("Query embedding must have shape (1, dimension).")
    if query_embedding.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match FAISS index.")

    faiss.normalize_L2(query_embedding)
    similarities, indices = index.search(query_embedding, top_k)

    results = []
    for similarity, idx_pos in zip(similarities[0], indices[0]):
        if idx_pos < 0 or idx_pos >= len(chunks):
            continue
        chunk = chunks[idx_pos]
        results.append(
            {
                "similarity": float(similarity),
                "chunk_id": chunk.get("chunk_id"),
                "section": chunk.get("section"),
                "project": chunk.get("project"),
                "text": chunk.get("text"),
            }
        )

    return results