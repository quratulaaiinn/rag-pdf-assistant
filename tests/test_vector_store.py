import pytest

import embeddings
import pgvector_store
import vector_store
from vector_store import ChromaStore, create_store


def chunk(doc_id, page_number, index, text, filename="a.pdf"):
    return {
        "chunk_id": f"{doc_id}:{page_number}:{index}",
        "doc_id": doc_id,
        "filename": filename,
        "page_number": page_number,
        "text": text,
    }


CHUNKS = [chunk("doc1", 1, 0, "apples"), chunk("doc1", 2, 0, "bananas"), chunk("doc2", 1, 0, "cherries", "b.pdf")]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


@pytest.fixture
def store(tmp_path):
    store = ChromaStore(tmp_path)
    store.add_chunks(CHUNKS, VECTORS)
    return store


def test_search_returns_closest_chunk_with_metadata_and_score(store):
    results = store.search([0.0, 1.0, 0.0], top_k=2)

    assert len(results) == 2
    best = results[0]
    assert best == {
        "chunk_id": "doc1:2:0",
        "doc_id": "doc1",
        "filename": "a.pdf",
        "page_number": 2,
        "text": "bananas",
        "score": pytest.approx(1.0, abs=1e-5),
    }
    assert results[0]["score"] > results[1]["score"]


def test_cosine_score(store):
    # Cosine ignores length: a scaled copy of a vector still scores 1.
    results = store.search([0.0, 0.0, 5.0], top_k=1)
    assert results[0]["chunk_id"] == "doc2:1:0"
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_reupload_creates_no_duplicates(store):
    store.add_chunks(CHUNKS, VECTORS)
    assert store.collection.count() == 3


def test_persists_across_instances(store, tmp_path):
    reopened = ChromaStore(tmp_path)
    assert reopened.collection.count() == 3
    assert reopened.search([1.0, 0.0, 0.0], top_k=1)[0]["text"] == "apples"


def test_has_and_delete_document(store):
    assert store.has_document("doc1")
    store.delete_document("doc1")
    assert not store.has_document("doc1")
    assert store.has_document("doc2")
    assert store.collection.count() == 1


def test_list_documents_one_entry_per_document(store):
    assert store.list_documents() == [{"doc_id": "doc1", "filename": "a.pdf"}, {"doc_id": "doc2", "filename": "b.pdf"}]


def test_list_documents_empty(tmp_path):
    assert ChromaStore(tmp_path).list_documents() == []


def test_search_empty_store(tmp_path):
    assert ChromaStore(tmp_path).search([1.0, 0.0, 0.0], top_k=3) == []


def test_mismatched_embeddings_raise(tmp_path):
    with pytest.raises(ValueError):
        ChromaStore(tmp_path).add_chunks(CHUNKS, VECTORS[:2])


def test_create_store_chroma(monkeypatch):
    monkeypatch.setattr(vector_store, "ChromaStore", lambda: "chroma store")

    assert create_store("chroma") == "chroma store"


def test_create_store_pgvector_uses_embedder_dimension(monkeypatch):
    # No database: the PgVectorStore class is replaced, so this only checks the selection.
    monkeypatch.setattr(embeddings, "embedding_dimension", lambda: 384)
    monkeypatch.setattr(pgvector_store, "PgVectorStore", lambda dimension: f"pgvector store ({dimension})")

    assert create_store("pgvector") == "pgvector store (384)"


def test_create_store_unknown_backend():
    with pytest.raises(ValueError, match="Unknown VECTOR_BACKEND 'faiss'"):
        create_store("faiss")
