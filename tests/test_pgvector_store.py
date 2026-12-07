import psycopg
import pytest

import config
from embeddings import embedding_dimension
from pgvector_store import PgVectorStore

# These tests need a real PostgreSQL with pgvector. They only touch rows whose doc_id starts with "pgtest-".
DOCS = ["pgtest-1", "pgtest-2"]


@pytest.fixture
def store():
    if not config.DATABASE_URL:
        pytest.skip("DATABASE_URL is not set; pgvector tests need a real PostgreSQL with the pgvector extension")
    try:
        store = PgVectorStore(embedding_dimension(), config.DATABASE_URL)
    except psycopg.OperationalError as e:
        pytest.skip(f"PostgreSQL at DATABASE_URL is not reachable: {e}")
    for doc_id in DOCS:
        store.delete_document(doc_id)
    yield store
    for doc_id in DOCS:
        store.delete_document(doc_id)
    store.conn.close()


def unit(index, scale=1.0):
    vector = [0.0] * embedding_dimension()
    vector[index] = scale
    return vector


def chunk(doc_id, page_number, index, text, filename="a.pdf"):
    return {"chunk_id": f"{doc_id}:{page_number}:{index}", "doc_id": doc_id, "filename": filename, "page_number": page_number, "text": text}


CHUNKS = [chunk("pgtest-1", 1, 0, "apples"), chunk("pgtest-1", 2, 0, "bananas"), chunk("pgtest-2", 1, 0, "cherries", "b.pdf")]


@pytest.fixture
def filled(store):
    store.add_chunks(CHUNKS, [unit(0), unit(1), unit(2)])
    return store


def count_test_rows(store):
    return store.conn.execute("SELECT count(*) FROM chunks WHERE doc_id LIKE 'pgtest-%'").fetchone()[0]


def test_search_returns_closest_chunk_with_metadata_and_score(filled):
    results = filled.search(unit(1), top_k=2)

    assert results[0] == {
        "chunk_id": "pgtest-1:2:0",
        "doc_id": "pgtest-1",
        "filename": "a.pdf",
        "page_number": 2,
        "text": "bananas",
        "score": pytest.approx(1.0, abs=1e-5),
    }
    assert results[0]["score"] > results[1]["score"]


def test_cosine_score(filled):
    # Cosine ignores length: a scaled copy of a vector still scores 1.
    result = filled.search(unit(2, scale=5.0), top_k=1)[0]
    assert result["chunk_id"] == "pgtest-2:1:0"
    assert result["score"] == pytest.approx(1.0, abs=1e-5)


def test_hnsw_index_uses_cosine_ops(store):
    indexdef = store.conn.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding_idx'").fetchone()[0]
    assert "hnsw" in indexdef
    assert "vector_cosine_ops" in indexdef


def test_reupload_creates_no_duplicates(filled):
    filled.add_chunks(CHUNKS, [unit(0), unit(1), unit(2)])
    assert count_test_rows(filled) == 3


def test_upsert_updates_existing_chunk(filled):
    filled.add_chunks([{**CHUNKS[0], "text": "green apples"}], [unit(0)])
    assert filled.search(unit(0), top_k=1)[0]["text"] == "green apples"
    assert count_test_rows(filled) == 3


def test_persists_across_connections(filled):
    reopened = PgVectorStore(embedding_dimension(), config.DATABASE_URL)
    try:
        assert reopened.search(unit(0), top_k=1)[0]["text"] == "apples"
    finally:
        reopened.conn.close()


def test_has_and_delete_document(filled):
    assert filled.has_document("pgtest-1")
    filled.delete_document("pgtest-1")
    assert not filled.has_document("pgtest-1")
    assert filled.has_document("pgtest-2")
    assert count_test_rows(filled) == 1


def test_list_documents(filled):
    test_docs = [d for d in filled.list_documents() if d["doc_id"].startswith("pgtest-")]
    assert test_docs == [{"doc_id": "pgtest-1", "filename": "a.pdf"}, {"doc_id": "pgtest-2", "filename": "b.pdf"}]


def test_mismatched_embeddings_raise(store):
    with pytest.raises(ValueError):
        store.add_chunks(CHUNKS, [unit(0)])
