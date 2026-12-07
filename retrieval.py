import config
from embeddings import embed_query
from vector_store import VectorStore


def retrieve(question: str, store: VectorStore, top_k: int = config.TOP_K) -> list[dict]:
    return store.search(embed_query(question), top_k)
