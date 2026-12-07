import math

import pytest

import embeddings


def norm(vector):
    return math.sqrt(sum(x * x for x in vector))


def test_dimension_matches_model():
    assert embeddings.embedding_dimension() == 384  # all-MiniLM-L6-v2


def test_documents_shape_and_normalized():
    vectors = embeddings.embed_documents(["first chunk", "second chunk", "third chunk"], batch_size=2)

    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == embeddings.embedding_dimension()
        assert norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_query_shape_and_normalized():
    vector = embeddings.embed_query("what is in the document?")

    assert len(vector) == embeddings.embedding_dimension()
    assert norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_query_and_document_share_one_space():
    docs = embeddings.embed_documents(["The cat sat on the mat.", "Quarterly revenue grew by ten percent."])
    query = embeddings.embed_query("How much did revenue increase?")

    scores = [sum(q * d for q, d in zip(query, doc)) for doc in docs]
    assert scores[1] > scores[0]


def test_model_is_loaded_once():
    assert embeddings.get_model() is embeddings.get_model()


def test_empty_documents():
    assert embeddings.embed_documents([]) == []


def test_empty_query_raises():
    with pytest.raises(ValueError):
        embeddings.embed_query("   ")
