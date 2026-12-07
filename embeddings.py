from functools import lru_cache

from sentence_transformers import SentenceTransformer

import config


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embedding_dimension() -> int:
    return get_model().get_embedding_dimension()


def embed_documents(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    vectors = get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("Query is empty")
    return get_model().encode(text, normalize_embeddings=True).tolist()
