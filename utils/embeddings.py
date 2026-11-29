"""
Resume Embeddings.

Embedding model configuration is centralized in:
    utils.llm_config.py
"""

from sentence_transformers import SentenceTransformer
from utils.llm_config import EMBEDDING_MODEL_NAME, HF_TOKEN

MODEL_NAME = EMBEDDING_MODEL_NAME

embedding_kwargs = {}
if HF_TOKEN:
    embedding_kwargs["token"] = HF_TOKEN

embedding_model = SentenceTransformer(
    MODEL_NAME,
    **embedding_kwargs,
)


def generate_embeddings(texts):
    """Generate normalized vector embeddings for a list of text chunks."""
    if not isinstance(texts, list):
        raise ValueError("texts must be a list.")
    if not texts:
        raise ValueError("texts cannot be empty.")

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"texts[{index}] must be a string.")
        if not text.strip():
            raise ValueError(f"texts[{index}] cannot be empty.")

    return embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def create_embeddings(texts):
    """Compatibility wrapper used by the vector store."""
    return generate_embeddings(texts)


def create_query_embedding(query):
    """Generate a 2D embedding array for a single search query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    return create_embeddings([query])


def get_embedding_dimension():
    """Return the dimensionality of the embedding model."""
    return embedding_model.get_sentence_embedding_dimension()


def get_embedding_model_name():
    """Return the configured embedding model name."""
    return MODEL_NAME