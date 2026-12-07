from abc import ABC, abstractmethod
from pathlib import Path

import chromadb

import config


class VectorStore(ABC):
    @abstractmethod
    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int) -> list[dict]: ...

    @abstractmethod
    def has_document(self, doc_id: str) -> bool: ...

    @abstractmethod
    def delete_document(self, doc_id: str) -> None: ...

    @abstractmethod
    def list_documents(self) -> list[dict]:
        """One {"doc_id", "filename"} per stored document, sorted by filename."""


class ChromaStore(VectorStore):
    def __init__(self, path: Path = config.CHROMA_DIR):
        client = chromadb.PersistentClient(path=str(path), settings=chromadb.Settings(anonymized_telemetry=False))
        # embedding_function=None: we always pass our own vectors from embeddings.py.
        self.collection = client.get_or_create_collection(
            name="chunks",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Need exactly one embedding per chunk")
        if not chunks:
            return
        # Upsert by chunk_id so re-uploading the same PDF overwrites instead of duplicating.
        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[
                {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "filename": c["filename"], "page_number": c["page_number"]}
                for c in chunks
            ],
        )

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {**metadata, "text": text, "score": 1 - distance}
            for text, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]

    def has_document(self, doc_id: str) -> bool:
        return len(self.collection.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"]) > 0

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def list_documents(self) -> list[dict]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"]
        filenames = {m["doc_id"]: m["filename"] for m in metadatas}
        return [{"doc_id": d, "filename": f} for d, f in sorted(filenames.items(), key=lambda item: item[1])]


def create_store(backend: str = config.VECTOR_BACKEND) -> VectorStore:
    if backend == "chroma":
        return ChromaStore()
    if backend == "pgvector":
        # Imported here: pgvector_store imports this module, and psycopg is only loaded when used.
        from embeddings import embedding_dimension
        from pgvector_store import PgVectorStore
        return PgVectorStore(embedding_dimension())
    raise ValueError(f"Unknown VECTOR_BACKEND '{backend}'. Use chroma or pgvector.")
