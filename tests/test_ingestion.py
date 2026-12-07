import hashlib

import pymupdf
import pytest

import ingestion
from ingestion import extract_pages, index_pdf
from vector_store import ChromaStore


def make_pdf(page_texts, **save_options):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes(**save_options)
    doc.close()
    return data


def test_one_record_per_page():
    data = make_pdf(["First page", "Second page"])
    pages, skipped = extract_pages(data, "a.pdf")

    assert skipped == 0
    assert [p["page_number"] for p in pages] == [1, 2]
    assert [p["text"] for p in pages] == ["First page", "Second page"]
    assert all(p["filename"] == "a.pdf" for p in pages)


def test_doc_id_is_sha256_of_bytes():
    data = make_pdf(["Hello"])
    pages, _ = extract_pages(data, "a.pdf")
    renamed, _ = extract_pages(data, "renamed.pdf")

    assert pages[0]["doc_id"] == hashlib.sha256(data).hexdigest()
    assert renamed[0]["doc_id"] == pages[0]["doc_id"]


def test_blank_pages_are_skipped_and_counted():
    data = make_pdf(["One", "", "Three", ""])
    pages, skipped = extract_pages(data, "a.pdf")

    assert skipped == 2
    assert [p["page_number"] for p in pages] == [1, 3]


def test_empty_bytes():
    with pytest.raises(ValueError, match="empty"):
        extract_pages(b"", "a.pdf")


def test_unreadable_pdf():
    with pytest.raises(ValueError, match="not a readable PDF"):
        extract_pages(b"this is not a pdf", "a.pdf")


def test_encrypted_pdf():
    data = make_pdf(["Secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    with pytest.raises(ValueError, match="encrypted"):
        extract_pages(data, "a.pdf")


def test_pdf_without_any_text():
    data = make_pdf(["", ""])
    with pytest.raises(ValueError, match="no extractable text"):
        extract_pages(data, "a.pdf")


@pytest.fixture
def embed_calls(monkeypatch):
    calls = []

    def fake_embed(texts):
        calls.append(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(ingestion, "embed_documents", fake_embed)
    return calls


def test_index_pdf_stores_chunks_once(tmp_path, embed_calls):
    store = ChromaStore(tmp_path)
    data = make_pdf(["First page", "", "Third page"])

    first = index_pdf(data, "a.pdf", store)
    again = index_pdf(data, "renamed.pdf", store)

    doc_id = hashlib.sha256(data).hexdigest()
    assert first == {"doc_id": doc_id, "already_indexed": False, "chunks": 2, "skipped_pages": 1}
    assert again == {"doc_id": doc_id, "already_indexed": True, "chunks": 0, "skipped_pages": 0}
    assert len(embed_calls) == 1  # the second upload is not embedded again
    assert store.collection.count() == 2
    assert store.list_documents() == [{"doc_id": doc_id, "filename": "a.pdf"}]


def test_index_pdf_rejects_bad_pdf_without_storing(tmp_path, embed_calls):
    store = ChromaStore(tmp_path)

    with pytest.raises(ValueError, match="not a readable PDF"):
        index_pdf(b"not a pdf", "bad.pdf", store)
    assert store.collection.count() == 0
    assert embed_calls == []
