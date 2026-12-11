"""Lazy, process-reused Sentence Transformer embedding model."""
from functools import lru_cache

from utils.llm_config import EMBEDDING_MODEL_NAME, HF_TOKEN

MODEL_NAME = EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Embedding dependencies are missing. Install requirements.txt and restart."
        ) from error
    kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
    try:
        return SentenceTransformer(MODEL_NAME, **kwargs)
    except Exception as error:
        raise RuntimeError(
            "The embedding model could not be loaded. Check internet access, model cache and available memory."
        ) from error


def generate_embeddings(texts):
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list.")
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"texts[{index}] must be a non-empty string.")
    return _get_embedding_model().encode(
        texts, convert_to_numpy=True, normalize_embeddings=True
    )


def create_embeddings(texts):
    return generate_embeddings(texts)


def create_query_embedding(query):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    return create_embeddings([query])


def get_embedding_dimension():
    return _get_embedding_model().get_sentence_embedding_dimension()


def get_embedding_model_name():
    return MODEL_NAME
